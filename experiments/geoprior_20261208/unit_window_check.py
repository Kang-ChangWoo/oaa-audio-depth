"""Measure Replica off3 validation depth and model error beyond the 10 m audio window."""

import json
import math
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import data_0422 as DM
from _inp import load, prepare
from core.metrics import cos_lat

RUN = Path("comparison_geoprior/geoF_ctrlw4_det_s0")
OUTPUT = Path("experiments/geoprior_20261208/results/unit_window_check_val.json")
LIMIT_M = 10.0
BATCH_SIZE = 2
GROUPS = ("range_le_10m", "z_le_10m_and_range_gt_10m", "z_gt_10m")


def load_raw_z(sample):
    scene, front = sample
    path = Path(DM.ROOT) / scene / "erp_depth" / f"erp_depth_{front:03d}.npy"
    return torch.from_numpy(np.load(path).astype(np.float32, copy=False))


def fractions(pixel_weights):
    _, outside_unclamped, clamped = pixel_weights / pixel_weights.sum()
    return {
        "range_gt_10m": float(outside_unclamped + clamped),
        "z_gt_10m": float(clamped),
        "z_le_10m_and_range_gt_10m": float(outside_unclamped),
    }


@torch.inference_mode()
def measure():
    device = "cuda"
    base = DM._Base("val", "r8")
    model, dmode, nch, kind, poses, ckpt = load(str(REPO / RUN), DM, "best", device)
    if (dmode, kind, ckpt["args"].get("max_depth", LIMIT_M)) != ("r8", "spec", LIMIT_M):
        raise RuntimeError("Expected the r8 spectrogram model with a 10 m target scale")
    model_input = prepare(DM, ckpt["args"])
    batches = DM.loader("val", BATCH_SIZE, False, 5, dmode)
    # RotSet uses _Base._depth for both the clamped target and the valid mask.
    if not base.samples or batches.dataset.samples != base.samples:
        raise RuntimeError("Expected the loader to cover the full _Base validation index")

    h, w = DM.H, DM.W
    # Match model/oaa.py:_dir_pe's cell centers, using float64 at the 10 m boundary.
    el = (torch.arange(h, device=device, dtype=torch.float64)[:, None] + 0.5) / h * math.pi - math.pi / 2
    az = (torch.arange(w, device=device, dtype=torch.float64)[None, :] + 0.5) / w * 2 * math.pi - math.pi
    dx, dy, dz = el.cos() * az.sin(), el.sin(), el.cos() * az.cos()
    # range <= LIMIT_M is equivalent to z <= LIMIT_M * max(|dx|, |dy|, |dz|).
    z_at_window = LIMIT_M * torch.maximum(torch.maximum(dx.abs(), dy.abs()), dz.abs())
    latitude_weights = cos_lat(h, device).view(1, 1, h, 1)
    image_weights = np.empty((len(base), len(GROUPS)), dtype=np.float64)
    total_error = np.zeros(len(GROUPS), dtype=np.float64)
    scored = 0
    for batch in batches:
        idx = batch["idx"].tolist()
        if idx != list(range(scored, scored + len(idx))):
            raise RuntimeError("Unexpected validation loader order")
        raw = torch.stack([load_raw_z(base.samples[i]) for i in idx])[:, None]
        z = F.interpolate(raw, size=(h, w), mode="nearest")
        valid = batch["mask"].bool()
        target = batch["depth"]
        # Check equality on CPU, the device where _Base._depth normalizes its target.
        if not torch.equal(valid, torch.isfinite(z) & (z > 0)) or not torch.equal(
            target, torch.where(valid, (z / LIMIT_M).clamp(0, 1), 0.0)
        ):
            raise RuntimeError("Raw nearest-resized depths and _Base._depth disagree")
        z, valid, target = z.to(device), valid.to(device), target.to(device)

        x = model_input(batch, nch, dmode, device)
        with torch.autocast(device, dtype=torch.bfloat16):
            pred = model(x, view_poses=poses) if poses is not None else model(x)
        abs_error = (pred.float() * LIMIT_M - target * LIMIT_M).abs()

        in_window = z <= z_at_window
        clamped = z > LIMIT_M
        groups = torch.cat((in_window, ~in_window & ~clamped, clamped), dim=1)
        weights = (valid & groups) * latitude_weights
        image_weights[idx] = weights.sum(dim=(-2, -1), dtype=torch.float64).cpu().numpy()
        total_error += (abs_error * weights).sum(dim=(0, 2, 3), dtype=torch.float64).cpu().numpy()
        scored += len(idx)
        if scored % 200 == 0 or scored == len(base):
            print(f"Scored {scored}/{len(base)} validation images", file=sys.stderr, flush=True)

    if scored != len(base):
        raise RuntimeError("Validation scoring ended before the full split was covered")
    return base.samples, image_weights, total_error


def summarize(samples, image_weights, total_error):
    scenes = np.array([scene for scene, _ in samples])
    all_weights = image_weights.sum(axis=0)
    valid_weight = all_weights.sum()
    error_sum = total_error.sum()
    image_total = image_weights.sum(axis=1)
    has_valid = image_total > 0
    image_fraction = image_weights[has_valid, 1] / image_total[has_valid]
    if not len(image_fraction) or not np.isfinite(total_error).all():
        raise RuntimeError("Expected valid pixels and finite model errors")

    return {
        "split": "off3/val",
        "data_module": DM.__name__,
        "grid_hw": [DM.H, DM.W],
        "audio_window_samples": DM.WINDOW,
        "threshold_m": LIMIT_M,
        "run": str(RUN),
        "checkpoint": "best",
        "batch_size": BATCH_SIZE,
        "autocast_dtype": "bfloat16",
        "n_images": len(samples),
        "weighting": "cosine of the 256x512 ERP row-center latitude, pooled over valid pixels",
        "range_geometry": "nearest-resized raw cubemap z divided by max(abs(ERP ray)) at evaluation cell centers",
        "all_valid_pixel_fractions": fractions(all_weights),
        "per_scene_valid_pixel_fractions": {
            scene: {"n_images": int((scenes == scene).sum()), **fractions(image_weights[scenes == scene].sum(axis=0))}
            for scene in sorted(set(scenes.tolist()))
        },
        "per_image_z_le_10m_and_range_gt_10m": {
            "n_images_with_valid_pixels": int(has_valid.sum()),
            "mean": float(image_fraction.mean()),
            "median": float(np.median(image_fraction)),
            "p90": float(np.percentile(image_fraction, 90)),
        },
        "model_pooled_weighted_mae_m": float(error_sum / valid_weight),
        "model_error_by_group": {
            group: {
                "weighted_mean_abs_error_m": float(error / weight) if weight else None,
                "weighted_pixel_share": float(weight / valid_weight),
                "weighted_error_share": float(error / error_sum) if error_sum else None,
            }
            for group, weight, error in zip(GROUPS, all_weights, total_error)
        },
    }


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "5":
        raise SystemExit("Run inference with CUDA_VISIBLE_DEVICES=5")
    if os.environ.get("DATA_MODULE") != "data_0422" or os.environ.get("R0422_SPLIT", "off3") != "off3":
        raise SystemExit("Set DATA_MODULE=data_0422 and R0422_SPLIT=off3")
    if DM.WINDOW != 2799 or DM.MAX_DEPTH != LIMIT_M or (DM.H, DM.W) != (256, 512):
        raise SystemExit("Expected the Replica 2799-sample window and 256x512 10 m targets")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = json.dumps(summarize(*measure()), indent=2, allow_nan=False)
    destination = REPO / OUTPUT
    with NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        temp.write(output + "\n")
    try:
        if temporary_path.read_text() != output + "\n":
            raise OSError("Result write verification failed")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    main()
