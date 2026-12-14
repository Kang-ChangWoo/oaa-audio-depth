"""Synthesize each Replica r8 sample from just its own front step's Ambisonic render."""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
from scipy.fft import rfft, irfft, rfftfreq

import data_0422 as replica
from data_ssyn import WINDOW
from experiments.ambi_20261213.build_cache import file_md5
from experiments.sph_20261214 import observability as fit

SIBLING_RESPONSE = fit.HERE / "results/ear_response_sh.npz"
LOCAL_RESPONSE = HERE / "results-local/sibling-fit/results/ear_response_sh.npz"
CONVENTION = HERE / "convention.json"
MANIFEST = "ssyn8_manifest.json"
BATCH = 16
DIRECT = ("Zero sample 0 in all stored SH channels as in the fit, taper the final 256 samples, "
          "and add the fixed fitted complex intercept once per ear and heading before iFFT. "
          "Keep its delay and gain, consistent with the rendered r8 reader retaining direct sound.")


def sha256(path):
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def replica_splits():
    splits = {name: dict(Counter(scene for scene, _ in replica._index(name)))
              for name in ("train", "val", "test")}
    if ([len(split) for split in splits.values()] != [12, 3, 3]
            or any(n != 400 for counts in splits.values() for n in counts.values())):
        raise ValueError(f"expected complete Replica off3 splits, got {splits}")
    return splits


def ear_response(path=None):
    if path is None:
        path = SIBLING_RESPONSE if SIBLING_RESPONSE.is_file() else LOCAL_RESPONSE
    with np.load(path, allow_pickle=False) as blob:
        g = blob["G"]
        if (g.shape != (fit.NT // 2 + 1, fit.NCH + 1, 2) or not np.isfinite(g).all()
                or not np.array_equal(blob["freqs"], rfftfreq(fit.NT, 1 / fit.SR))):
            raise ValueError(f"unexpected ear response in {path}")
        order = blob["heading_order_deg"].tolist()
    meta = {"response_file": str(path.relative_to(REPO)), "sha256": sha256(path),
            "fit_code": str(Path(fit.__file__).relative_to(REPO)),
            "fit_code_sha256": sha256(Path(fit.__file__)),
            "estimator": "instrumental-variable least squares per 4096-point FFT bin",
            "split": "Replica off3 train only", "train_scenes": replica._scenes("train"),
            "heading_order_deg_erp": order}
    if len(meta["train_scenes"]) != 12:
        raise ValueError("expected 12 train scenes for the fit")
    return g, meta


class Synthesizer:
    def __init__(self, g):
        self.g = g.astype(np.complex128)
        self.filters = {}

    def scene(self, scene, count, heading_order):
        amb = np.load(Path(os.environ["AMBI_CACHE"]) / f"{scene}_ambi5.npy", mmap_mode="r",
                      allow_pickle=False)
        if amb.dtype != np.float32 or amb.shape != (count, fit.NCH, fit.NT):
            raise ValueError(f"{scene}: unexpected order-5 cache shape or dtype")
        yaws, pos = fit.world_yaws(scene, count)
        groups = pos.reshape(-1, 4, 3)
        if not np.allclose(groups, groups[:, :1], atol=1e-6, rtol=0):
            raise ValueError(f"{scene}: four-step groups must share a position")
        rel = yaws.reshape(-1, 4) - yaws[::4, None]
        if not np.allclose(np.exp(1j * rel), np.exp(1j * np.deg2rad(heading_order)), atol=1e-7):
            raise ValueError(f"{scene}: relative physical yaw order differs from the fitted data")
        return amb, np.round(yaws % (2 * np.pi), 9)

    def synthesize(self, renders, target_yaws):
        """Input (batch,36,4096) and (batch,headings); output (batch,headings,2,2799)."""
        amb = np.asarray(renders, dtype=np.float64)
        amb = fit.taper(amb)
        amb[..., 0] = 0.0
        field = rfft(amb, axis=-1)
        predicted = np.empty((*target_yaws.shape, 2, self.g.shape[0]), np.complex128)
        for yaw in np.unique(target_yaws):
            if yaw not in self.filters:
                # Compose the head-frame projection with the ear filters before inference.
                self.filters[yaw] = np.einsum("fhe,hc->fce", self.g[:, :fit.NCH], fit.stored_to_head(yaw))
            rows, slots = np.nonzero(target_yaws == yaw)
            predicted[rows, slots] = (np.einsum("ncf,fce->nef", field[rows], self.filters[yaw])
                                      + self.g[:, fit.NCH].T)
        return irfft(predicted, n=fit.NT, axis=-1)[..., :WINDOW].astype(np.float32)


def r8_steps(fronts):
    return np.array([replica._group_steps(i, replica._OFFS["r8"]) for i in fronts])


def build_scene(synth, root, scene, count, heading_order):
    amb, yaws = synth.scene(scene, count, heading_order)
    path = root / f"{scene}_ssyn8.npy"
    shape = (count, replica.IN_CH["r8"], WINDOW)
    with NamedTemporaryFile(prefix=f"{path.name}.", suffix=".part", dir=root, delete=False) as stream:
        temp = Path(stream.name)
    try:
        audio = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=shape)
        for start in range(0, count, BATCH):
            fronts = slice(start, min(start + BATCH, count))
            targets = r8_steps(range(fronts.start, fronts.stop))
            ears = synth.synthesize(amb[fronts], yaws[targets])
            if not np.isfinite(ears).all():
                raise ValueError(f"{scene}: nonfinite synthesis in rows {fronts}")
            audio[fronts] = ears.reshape(-1, *shape[1:])
        audio.flush()
        del audio
        info = {"file": path.name, "shape": list(shape), "dtype": "float32",
                "bytes": temp.stat().st_size, "md5": file_md5(temp)}
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return info


def main():
    g, source = ear_response()
    synth = Synthesizer(g)
    root = Path(os.environ["AMBI_CACHE"])
    scenes = {}
    for split, counts in replica_splits().items():
        for scene, count in counts.items():
            info = build_scene(synth, root, scene, count, source["heading_order_deg_erp"])
            scenes[scene] = {"split": split, **info}
            print(f"{scene}: {count} r8 samples, md5 {info['md5']}", flush=True)
    write_json(root / MANIFEST, {
        "ear_response": source, "convention_sha256": sha256(CONVENTION),
        "direct": DIRECT, "src_samples": fit.NT, "sample_rate_hz": fit.SR,
        "plane_order": replica._CH["r8"],
        "front": "row i uses only Ambisonic render i; heading slots follow data_0422._group_steps",
        "total_bytes": sum(x["bytes"] for x in scenes.values()), "scenes": scenes,
    })


if __name__ == "__main__":
    main()
