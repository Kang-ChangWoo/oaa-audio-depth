"""Cache frozen r8 reference predictions and echo envelopes without held-out targets."""
import argparse
from collections import Counter
from functools import lru_cache
from io import BytesIO
import os
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from experiments.ambi_20261213.score_pair import per_image_mae, prepare
from experiments.sphfield_20261214.readout import FrozenOAA, load_reference
from core.metrics import cos_lat
from .echo_features import BINS, HOP, WIN, calibrate, calibration_samples, log_envelope
from .echo_features import output_root, raw_pair, write_json
from .forward import resize_depth

SPLITS = ("train", "val", "test")
PRED_BATCH, WORKERS = 4, 8


class PredictionInputs(Dataset):
    def __init__(self, dm, split, samples, origin):
        self.ds = dm._Base(split, "r8")
        self.samples = samples
        self.dm = dm
        self.read_wave = lru_cache(maxsize=4)(raw_pair)
        self.origin = origin
        self.frames = origin + HOP * (BINS - 1) + WIN // 2

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        scene, front = self.samples[idx]
        dm = self.dm
        steps = dm._group_steps(front, dm._OFFS["r8"])
        raw = {slot: self.read_wave(dm, scene, step, self.frames)
               for slot, step in zip(dm._OFFS["r8"], steps, strict=True)}
        wave = torch.stack([raw[slot][ear] for slot, ear in dm._CH["r8"]])
        record = {"idx": idx, "spec": dm._spec(scene, front, "r8"),
                  "echo": log_envelope(wave, self.origin).flatten(0, 1)}
        if self.ds.split == "train":
            record["depth"], record["mask"] = self.ds._depth(scene, front)
        return record


class Targets(Dataset):
    def __init__(self, dm, split, samples):
        self.ds = dm._Base(split, "r8")
        if self.ds.samples != samples:
            raise ValueError("cached sample order differs from data_0422")
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        depth, mask = self.ds._depth(*self.samples[idx])
        return {"idx": idx, "depth": depth, "mask": mask}


def image_mae(pred, gt, mask, max_depth):
    latitude = cos_lat(gt.size(-2), gt.device).view(1, 1, -1, 1)
    return per_image_mae((pred.float() * max_depth - gt * max_depth).abs(), latitude * mask)


def depth_batches(cache, split):
    with ZipFile(cache / f"d0_{split}.zip") as archive:
        start = 0
        for name in archive.namelist():
            if name != f"{start}.npy":
                raise ValueError(f"unordered {split} prediction cache")
            batch = torch.from_numpy(np.load(BytesIO(archive.read(name)), allow_pickle=False))
            yield start, batch
            start += batch.size(1) if split == "train" else batch.size(0)


@torch.inference_mode()
def predict(frozen: FrozenOAA, dm, args, digest, cache, device, smoke):
    inp = prepare(dm, args)
    train_samples = dm._index("train")
    calibration = calibrate(dm, train_samples)
    write_json(cache / "delay_origin.json", calibration)
    dm._spec1 = lru_cache(maxsize=4)(dm._spec1)
    metadata = {"split": "off3", "smoke": smoke, "max_depth": dm.MAX_DEPTH,
                "checkpoint_sha256": digest, "reference_run": args["run_name"],
                "samples": {}}
    for split in (("train",) if smoke else SPLITS):
        samples = (calibration_samples(train_samples) if smoke else
                   train_samples if split == "train" else dm._index(split))
        counts = Counter(scene for scene, _ in samples)
        if not smoke and (len(counts) != (12 if split == "train" else 3)
                          or set(counts.values()) != {400}):
            raise ValueError(f"incomplete Replica off3 {split} split")
        inputs = PredictionInputs(dm, split, samples, calibration["direct_origin_samples"])
        batches = DataLoader(inputs, batch_size=PRED_BATCH, shuffle=False,
                             num_workers=0 if smoke else WORKERS, pin_memory=device == "cuda")
        echoes = np.empty((len(samples), 32, BINS), dtype=np.float16)
        with ZipFile(cache / f"d0_{split}.zip", "x", compression=ZIP_DEFLATED,
                     compresslevel=1) as archive:
            for batch in batches:
                start = int(batch["idx"][0])
                x = inp(batch, 8, "r8", device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    d0 = frozen(x, view_poses=frozen.poses).float()
                if not torch.isfinite(d0).all():
                    raise ValueError("nonfinite frozen reference depth")
                if split == "train":
                    filled = torch.where(batch["mask"].to(device).bool(),
                                         batch["depth"].to(device), d0)
                    d0 = torch.stack((resize_depth(d0), resize_depth(filled)))
                with archive.open(f"{start}.npy", "w") as entry:
                    np.save(entry, d0.half().cpu().numpy(), allow_pickle=False)
                echoes[start:start + len(x)] = batch["echo"].numpy()
        with (cache / f"echo_{split}.npy").open("xb") as stream:
            np.save(stream, echoes, allow_pickle=False)
        metadata["samples"][split] = samples
        print(f"Cached {split}: {len(samples)} images", flush=True)
    write_json(cache / "index.json", metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="CPU only, 24 train samples")
    opts = parser.parse_args()
    if opts.smoke and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' for the CPU smoke run")
    device = "cpu" if opts.smoke else "cuda"
    cache = output_root() / "echofit_cache"
    cache.mkdir(parents=True, exist_ok=True)
    # Exclusive marker also guards a partially written cache.
    with (cache / "predict.started").open("x"):
        pass
    frozen, dm, args, digest = load_reference(device)
    predict(frozen, dm, args, digest, cache, device, opts.smoke)


if __name__ == "__main__":
    main()
