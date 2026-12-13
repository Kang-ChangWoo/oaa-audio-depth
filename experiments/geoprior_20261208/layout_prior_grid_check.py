"""Score the same oracle kNN maps on both grids using the archived off3 depth cache.

CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=4 python layout_prior_grid_check.py CACHE_DIR
"""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

import layout_prior_check as prior
import data_0422 as data
from core.metrics import cos_lat


class CachedSplit:
    """Adapt metre-valued float16 cache maps to the prior's depth loader."""

    def __init__(self, root, split, scenes):
        self.split = split
        self.samples = [(scene, front) for scene in scenes for front in range(400)]
        expected = [f"{scene}/{front // 4}/{90 * (front % 4)}" for scene, front in self.samples]
        with np.load(root / f"{split}.npz", allow_pickle=False) as cache:
            if cache["keys"].tolist() != expected:
                raise ValueError(f"Unexpected {split} scenes or pose order in cache")
            self.depths = cache["depth"]
        if self.depths.shape != (len(expected), data.H, data.W) or self.depths.dtype != np.float16:
            raise ValueError(f"Unexpected {split} cache shape or dtype")
        self.indices = {sample: i for i, sample in enumerate(self.samples)}

    def __len__(self):
        return len(self.samples)

    def _depth(self, scene, front):
        depth = torch.from_numpy(self.depths[self.indices[scene, front]].astype(np.float32))[None]
        valid = torch.isfinite(depth) & (depth > 0)
        return torch.where(valid, depth / data.MAX_DEPTH, 0).clamp(0, 1), valid.float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_dir", type=Path, help="off3 cache folder with train.npz and val.npz")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('Run with CUDA_VISIBLE_DEVICES=""')
    torch.set_num_threads(1)
    split = data._SPLITS["off3"]
    with np.load(args.cache_dir / "train.npz", allow_pickle=False) as cache:
        train_scenes = sorted({key.split("/")[0] for key in cache["keys"]})
    if len(train_scenes) != 12 or set(train_scenes).intersection(split["val"] + split["test"]):
        raise ValueError("Expected 12 training scenes disjoint from off3 val and test")
    train = CachedSplit(args.cache_dir, "train", train_scenes)
    val = CachedSplit(args.cache_dir, "val", split["val"])
    train_depths, train_masks = prior.load_maps(train)
    val_depths, val_masks = prior.load_maps(val)
    coarse_lat = cos_lat(prior.HEIGHT, "cpu").numpy()[None, :, None]
    train_columns = prior.column_sums(train_depths, train_masks * coarse_lat)
    train_desc, _ = prior.descriptor(train_columns)
    coarse_weights = val_masks * coarse_lat
    val_desc, _ = prior.descriptor(prior.column_sums(val_depths, coarse_weights))
    template = prior.mean_map(train_depths, train_masks)
    print("Searching kNN-8 with azimuth alignment", file=sys.stderr, flush=True)
    _, aligned, _ = prior.knn_predictions(
        train_depths, train_masks, template, train_columns, train_desc, val_desc
    )
    coarse_errors = (np.abs(aligned - val_depths) * coarse_weights).sum(axis=(1, 2), dtype=np.float64)
    coarse_mae = coarse_errors * data.MAX_DEPTH / coarse_weights.sum(axis=(1, 2), dtype=np.float64)

    native_lat = cos_lat(data.H, "cpu").view(1, data.H, 1)
    native_mae = []
    for pred, sample in zip(aligned, val.samples, strict=True):
        depth, mask = val._depth(*sample)
        # Retain the same coarse prediction, changing only the grid used to measure error.
        pred = torch.from_numpy(pred).repeat_interleave(data.H // prior.HEIGHT, dim=0)
        pred = pred.repeat_interleave(data.W // prior.WIDTH, dim=1)
        weights = native_lat * mask
        error = ((pred * data.MAX_DEPTH - depth * data.MAX_DEPTH).abs() * weights).sum()
        native_mae.append(float(error / weights.sum().clamp_min(1e-6)))

    print(json.dumps({
        "dataset": "Replica data_0422/off3, archived float16 cache",
        "prior": "d_knn_aligned",
        "n_train": len(train),
        "n_val": len(val),
        "mae_m_64x128": float(coarse_mae.mean()),
        "mae_m_256x512": float(np.mean(native_mae)),
        "mae_m_256x512_by_scene": {
            scene: float(np.mean(native_mae[i * 400:(i + 1) * 400]))
            for i, scene in enumerate(split["val"])
        },
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
