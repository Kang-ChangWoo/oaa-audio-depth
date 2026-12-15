"""Data check (CPU, no model): per scene, does the inter-ear level difference follow depth asymmetry left-right
(slots 0, 2) and front-back (slots 1, 3)? Physical heading sign. Looks for mirrored or mis-framed scenes."""
import json, math, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = ""; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch; torch.set_num_threads(1)
which = sys.argv[1]
import importlib; dm = importlib.import_module({"replica": "data_0422", "mp3d": "data_mp3d"}[which])
from model.oaa import _dir_pe
ds = dm.RotSet("train", "r8"); d3 = _dir_pe(64, 128, "cpu")[:, :3].numpy().reshape(64, 128, 3)
wl = np.cos((np.arange(64) + .5) / 64 * np.pi - np.pi / 2)[:, None]
def one(i):
    s = ds[int(i)]; e = (s["spec"].numpy().astype(np.float64)[:, 21:85, 16:] ** 2).sum((1, 2)) + 1e-12
    f = lambda t: torch.nn.functional.interpolate(t[None].float(), size=(64, 128), mode="nearest")[0, 0].numpy()
    near = np.where(f(s["mask"]) > 0, 1 / np.maximum(f(s["depth"]), 1e-3) ** 2, 0) * wl; t = near.sum()
    if t <= 0: return None
    v = (near[..., None] * d3).sum((0, 1)) / t                     # mean nearness vector: x right, z front
    out = [10 * np.log10(e[2 * o] / e[2 * o + 1]) for o in range(4)]
    side = [-v[0], -v[2], v[0], v[2]]                              # left-ear side of slot o at azimuth -90 o - 90
    return ds.samples[int(i)][0], out, side
if __name__ == "__main__":
    idx = range(0, len(ds), 1 if which == "replica" else 3)
    with Pool(24) as p: r = [x for x in p.imap(one, idx, 32) if x is not None]
    sc = np.array([x[0] for x in r]); I = np.array([x[1] for x in r]); S = np.array([x[2] for x in r])
    c = lambda m, o: float(np.corrcoef(I[m, o], S[m, o])[0, 1])
    res = {"n": len(r), "pooled_by_slot": [c(np.ones(len(r), bool), o) for o in range(4)],
           "per_scene": {s: [c(sc == s, o) for o in range(4)] for s in sorted(set(sc.tolist()))}}
    P = np.array(list(res["per_scene"].values())); res["scene_mean_by_slot"] = P.mean(0).tolist(); res["scene_fraction_positive_by_slot"] = (P > 0).mean(0).tolist()
    (Path(__file__).resolve().parent / "results" / f"side_check_{which}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(which, {k: v for k, v in res.items() if k != "per_scene"})
