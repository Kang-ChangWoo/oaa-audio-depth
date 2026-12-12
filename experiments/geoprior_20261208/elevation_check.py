"""Probe Replica elevation targets from one binaural pair and from full-pair depth.

Run from the repository root after sourcing env.local.sh. Use `infer <maps.npz>`
with CUDA_VISIBLE_DEVICES=5 once, then `score <maps.npz>` with CUDA hidden.
"""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from readout_check import BATCH_SIZE, DM, HEADINGS, N_SAMPLES, RIDGE_LAM, RUN, YAW_SIGN, infer
from phase_probe import W_SCALE, pool, r2, ridge, sample_indices


N_TRAIN, N_VAL = 500, N_SAMPLES
OUTPUT = Path("experiments/geoprior_20261208/results/elevation_check_val.json")
SECTOR_EDGES = (-90, -45, 0, 45, 90)
POLAR_BAND_DEGREES = 20
TARGET_NAMES = ("ud", "ud_sectors[0]", "ud_sectors[1]", "ud_sectors[2]", "ud_sectors[3]",
                "ceiling_proxy", "floor_proxy")
FINE = "mag_64x8"
SMOOTH = "mag_8x8"
PHASE = "mag_plus_weighted_phase_16x8"
FEATURE_NAMES = (FINE, SMOOTH, PHASE)
CLEAR_FINE_GAIN = 0.10
POOR_MODEL_R2 = 0.50


@lru_cache(maxsize=None)
def target_regions(height, width):
    azimuth = (torch.arange(width) + 0.5) * (360 / width) - 180
    latitude = 90 - (torch.arange(height) + 0.5) * (180 / height)
    yaw = YAW_SIGN * 90 * torch.tensor(HEADINGS)
    relative = torch.remainder(azimuth[None, :] - yaw[:, None] + 180, 360) - 180
    fronts = (relative >= SECTOR_EDGES[0]) & (relative < SECTOR_EDGES[-1])
    edges = torch.tensor(SECTOR_EDGES)
    sectors = (relative[:, None, :] >= edges[:-1, None]) & (relative[:, None, :] < edges[1:, None])
    regions = torch.cat((fronts[:, None, :], sectors), dim=1).float()
    halves = torch.stack((latitude > 0, latitude < 0))
    poles = torch.stack((latitude >= 90 - POLAR_BAND_DEGREES, latitude <= -90 + POLAR_BAND_DEGREES))
    return latitude.deg2rad().cos()[:, None], regions, halves.float(), poles.float()


def elevation_targets(depth, mask):
    """Return one row per heading with upper-minus-lower and polar depth means."""
    h, w = depth.shape[-2:]
    latitude_weight, regions, halves, poles = target_regions(h, w)
    weights = latitude_weight * mask.reshape(h, w)
    weighted_depth = depth.reshape(h, w) * weights
    areas = (halves @ weights) @ regions.transpose(1, 2)
    sums = (halves @ weighted_depth) @ regions.transpose(1, 2)
    polar_areas = poles @ weights.sum(dim=1)
    means = sums / areas.masked_fill(areas <= 0, torch.nan)
    contrast = means[:, 0] - means[:, 1]
    polar_means = (poles @ weighted_depth.sum(dim=1)) / polar_areas.masked_fill(polar_areas <= 0, torch.nan)
    return torch.column_stack((contrast, polar_means.expand(len(HEADINGS), -1))).numpy()


def audio_features(wave):
    mag = torch.log1p(DM._stft_mag(wave))
    fine = F.adaptive_avg_pool2d(mag, (64, 8))
    smooth = F.avg_pool2d(fine, kernel_size=(8, 1))
    phase = pool(DM._stft_ipd1(wave))
    return fine.flatten().numpy(), smooth.flatten().numpy(), np.concatenate((pool(mag), phase))


def select(split, count):
    dataset = DM._Base(split, "r8")
    indices = sample_indices(dataset, count)
    if len(indices) != count:
        raise ValueError(f"Expected {count} {split} samples")
    return dataset, indices


def collect(dataset, indices, predictions=None):
    DM.IPD_MODE = "wcohn"
    DM.IPD_W_SCALE = W_SCALE
    features, ground_truth, model = [], [], []
    for i, index in enumerate(indices):
        scene, front = dataset.samples[index]
        depth, mask = dataset._depth(scene, front)
        ground_truth.append(elevation_targets(depth, mask))
        if predictions is not None:
            model.append(elevation_targets(predictions[i], mask))
        for step in DM._group_steps(front, HEADINGS):
            path = Path(DM.ROOT) / scene / "audio_wav" / f"audio_{step:03d}.wav"
            features.append(audio_features(DM._load_wave1(str(path))))
        if (i + 1) % 50 == 0:
            print(f"Collected {dataset.split} audio features {i + 1}/{len(indices)}",
                  file=sys.stderr, flush=True)
    return tuple(np.stack(values) for values in zip(*features)), np.concatenate(ground_truth), model


def target_scores(values):
    scores = values.round(6).tolist()
    return {"ud": scores[0], "ud_sectors": scores[1:5],
            "ceiling_proxy": scores[5], "floor_proxy": scores[6]}


def evaluate(xtr, ytr, xva, yva, model):
    valid_train, valid_val = np.isfinite(ytr), np.isfinite(yva)
    if not np.array_equal(valid_val, np.isfinite(model)):
        raise ValueError("Model and GT targets have different coverage")
    model_r2 = np.empty(len(TARGET_NAMES))
    probe_r2 = {name: np.empty_like(model_r2) for name in FEATURE_NAMES}
    control_r2 = {name: np.empty_like(model_r2) for name in FEATURE_NAMES}
    for j, (train_rows, val_rows) in enumerate(zip(valid_train.T, valid_val.T)):
        train, val = ytr[train_rows, j], yva[val_rows, j]
        if len(train) < 2 or len(val) < 2 or not np.any(val != val[0]):
            raise ValueError(f"Insufficient variation to score {TARGET_NAMES[j]}")
        model_r2[j] = r2(val, model[val_rows, j])
        shuffled = train[np.random.RandomState(0).permutation(len(train))]
        for name, train_features, val_features in zip(FEATURE_NAMES, xtr, xva):
            a, b = train_features[train_rows], val_features[val_rows]
            _, predictions = ridge(a, np.column_stack((train, shuffled)), b, lam=RIDGE_LAM)
            pred, control = predictions.T
            probe_r2[name][j], control_r2[name][j] = r2(val, pred), r2(val, control)
    return model_r2, probe_r2, control_r2, valid_train.sum(0), valid_val.sum(0)


def score(path):
    train, train_idx = select("train", N_TRAIN)
    val, val_idx = select("val", N_VAL)
    train_scenes = {train.samples[i][0] for i in train_idx}
    val_scenes = {val.samples[i][0] for i in val_idx}
    if train_scenes & val_scenes:
        raise ValueError("Expected scene-disjoint training and validation samples")
    with np.load(path) as saved:
        if not np.array_equal(saved["idx"], val_idx):
            raise ValueError("Predictions do not match the phase_probe validation order")
        predictions = torch.from_numpy(saved["depth"])
    if predictions.shape != (N_VAL, 1, DM.H, DM.W) or not predictions.isfinite().all():
        raise ValueError("Expected finite depth predictions on the dataset ERP grid")

    xtr, ytr, _ = collect(train, train_idx)
    xva, yva, model = collect(val, val_idx, predictions)
    model_r2, probe_r2, control_r2, valid_train, valid_val = evaluate(
        xtr, ytr, xva, yva, np.concatenate(model)
    )
    probes = {name: {"val_r2": target_scores(probe_r2[name]),
                     "shuffled_target_control_val_r2": target_scores(control_r2[name])}
              for name in FEATURE_NAMES}

    fine_gain = probe_r2[FINE] - probe_r2[SMOOTH]
    beats_model = {name: [target for target, win in zip(TARGET_NAMES, scores > model_r2) if win]
                   for name, scores in probe_r2.items()}
    fine_gain_with_poor_model = [target for target, gain, baseline in zip(TARGET_NAMES, fine_gain, model_r2)
                                 if gain >= CLEAR_FINE_GAIN and baseline < POOR_MODEL_R2]
    candidate = any(beats_model.values()) or bool(fine_gain_with_poor_model)
    readable = any(np.any((scores > 0) & (scores > control_r2[name]))
                   for name, scores in probe_r2.items())
    output = {
        "split": "Replica off3 train to scene-disjoint val",
        "selection": "phase_probe.sample_indices, seed 0",
        "val_scenes": sorted(val_scenes),
        "n_train_samples": len(train_idx), "n_train_pairs": len(ytr),
        "n_val_samples": len(val_idx), "n_val_pairs": len(yva),
        "n_valid_train_pairs_by_target": target_scores(valid_train),
        "n_valid_val_pairs_by_target": target_scores(valid_val),
        "yaw_sign": YAW_SIGN, "heading_slots": list(HEADINGS),
        "ud_sector_edges_deg": list(SECTOR_EDGES),
        "polar_band_deg_each": POLAR_BAND_DEGREES,
        "weighting": "cosine of ERP row-center latitude times GT valid mask for both maps",
        "ridge_lam": RIDGE_LAM, "shuffled_target_seed": 0,
        "model": {"run": str(RUN), "checkpoint": "best", "batch_size": BATCH_SIZE,
                  "autocast_dtype": "bfloat16", "val_r2": target_scores(model_r2)},
        "probe": probes,
        "fine_minus_smoothed_val_r2": target_scores(fine_gain),
        "gate": {
            "clear_fine_gain_min_r2": CLEAR_FINE_GAIN,
            "poor_model_r2_below": POOR_MODEL_R2,
            "probe_beats_model": beats_model,
            "clear_fine_gain_with_poor_model": fine_gain_with_poor_model,
            "candidate_unused_elevation": candidate,
            "decision": "go" if candidate else ("pivot" if readable else "kill"),
        },
    }
    payload = json.dumps(output, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=OUTPUT.parent, delete=False) as temp:
        tmp = Path(temp.name)
        temp.write(payload)
    try:
        if tmp.read_text() != payload:
            raise OSError("Result write verification failed")
        tmp.replace(OUTPUT)
    finally:
        tmp.unlink(missing_ok=True)
    print(payload, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("infer", "score"))
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    if args.predictions.suffix != ".npz":
        parser.error("predictions must end in .npz")
    devices = "5" if args.stage == "infer" else ""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != devices:
        parser.error(f"{args.stage} needs CUDA_VISIBLE_DEVICES={devices!r}")
    if os.environ.get("R0422_SPLIT", "off3") != "off3":
        parser.error("Expected Replica's off3 split")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "infer":
        infer(args.predictions)
    else:
        score(args.predictions)


if __name__ == "__main__":
    main()
