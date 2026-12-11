"""Compare model depth readouts with the per-pair audio probe on Replica validation.

Run `infer <predictions.npz>` on GPU 4 or 5, then `score <predictions.npz>`
with CUDA hidden. The predictions file is scratch space for normalized depth maps.
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import data_0422 as DM
from _inp import load, prepare
from phase_probe import W_SCALE, pool, r2, ridge, sample_indices, targets

RUN = Path("comparison_geoprior/geoF_ctrlw4_det_s0")
RESULTS = Path("experiments/geoprior_20261208/results")
OUTPUT = RESULTS / "readout_check_val.json"
REFERENCE = RESULTS / "phase_probe_val.json"
FEATURES = "magnitude_LR+weighted_phase_nearest"
N_SAMPLES = 250
N_FIT = 125
HEADINGS = tuple(range(4))
YAW_SIGN = -1
BATCH_SIZE = 2
RIDGE_LAM = 10.0
SECTOR_EDGES_DEG = list(range(-180, 181, 45))


@torch.inference_mode()
def infer(path):
    device = "cuda"
    model, mode, nch, kind, poses, ckpt = load(RUN, DM, "best", device)
    if (mode, nch, kind) != ("r8", 8, "spec") or ckpt["args"].get("max_depth", 10.0) != DM.MAX_DEPTH:
        raise RuntimeError("Expected the full four-pair model on the dataset's depth scale")
    model_input = prepare(DM, ckpt["args"])
    dataset = DM.RotSet("val", mode)
    idx = sample_indices(dataset, N_SAMPLES)
    if len(idx) != N_SAMPLES:
        raise RuntimeError("Validation dataset has fewer than 250 samples")
    batches = DataLoader(Subset(dataset, idx), batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    predictions, observed = [], []
    for batch in batches:
        x = model_input(batch, nch, mode, device)
        with torch.autocast(device, dtype=torch.bfloat16):
            pred = model(x, view_poses=poses) if poses is not None else model(x)
        predictions.append(pred.float().cpu().numpy())
        observed.extend(batch["idx"].tolist())
        if len(observed) % 50 == 0:
            print(f"Inferred {len(observed)}/{N_SAMPLES} validation maps", file=sys.stderr, flush=True)
    if observed != idx:
        raise RuntimeError("Model inference order differs from the probe's validation order")
    np.savez(path, idx=idx, depth=np.concatenate(predictions))


def sector_targets(depth, mask, yaw):
    h, w = depth.shape[-2:]
    az = (torch.arange(w) + 0.5) / w * 2 * math.pi - math.pi
    el = (torch.arange(h) + 0.5) / h * math.pi - math.pi / 2
    rel = torch.remainder(az - yaw + math.pi, 2 * math.pi) - math.pi
    sector = ((rel + math.pi) / (math.pi / 4)).long()
    weights = el.cos()[:, None] * mask.reshape(h, w)
    weighted_depth = depth.reshape(h, w) * weights
    image_mean = weighted_depth.sum() / weights.sum()
    membership = sector == torch.arange(8)[:, None]
    area = membership.float() @ weights.sum(dim=0)
    if (area <= 0).any():
        raise ValueError("A sector has no valid depth pixels")
    return (membership.float() @ weighted_depth.sum(dim=0) / area - image_mean).numpy()


def readouts(depth, mask, yaw):
    return np.concatenate((targets(depth, mask, yaw), sector_targets(depth, mask, yaw)))


def collect(samples, dataset, predictions=None):
    DM.IPD_MODE = "wcohn"
    DM.IPD_W_SCALE = W_SCALE
    audio, gt, model = [], [], []
    for i, (scene, front) in enumerate(samples):
        depth, mask = dataset._depth(scene, front)
        for heading, step in zip(HEADINGS, DM._group_steps(front, HEADINGS)):
            wav = DM._load_wave1(f"{DM.ROOT}/{scene}/audio_wav/audio_{step:03d}.wav")
            mag = pool(torch.log1p(DM._stft_mag(wav)))
            phase = pool(DM._stft_ipd1(wav))
            audio.append(np.concatenate((mag, phase)))
            yaw = YAW_SIGN * heading * math.pi / 2
            gt.append(readouts(depth, mask, yaw))
            if predictions is not None:
                model.append(readouts(predictions[i], mask, yaw))
    return np.stack(audio), np.stack(gt), np.stack(model) if model else None


def spearman(gt, pred):
    return [float(spearmanr(y, p).statistic) for y, p in zip(gt.T, pred.T)]


def summarize(audio, gt, model):
    cut = N_FIT * len(HEADINGS)
    test = gt[cut:]
    combined = np.column_stack((audio, model.astype(audio.dtype, copy=False)))
    _, audio_pred = ridge(audio[:cut], gt[:cut], audio[cut:], lam=RIDGE_LAM)
    _, combined_pred = ridge(combined[:cut], gt[:cut], combined[cut:], lam=RIDGE_LAM)
    audio_r2, combined_r2 = r2(test, audio_pred), r2(test, combined_pred)
    return {
        "model_readout_r2": r2(gt, model).tolist(),
        "model_readout_spearman": spearman(gt, model),
        "heldout_pairs": {
            "model_readout_r2": r2(test, model[cut:]).tolist(),
            "audio_only_ridge_r2": audio_r2.tolist(),
            "audio_plus_model_ridge_r2": combined_r2.tolist(),
            "ridge_r2_delta_from_model_columns": (combined_r2 - audio_r2).tolist(),
        },
    }


def score(path):
    dataset = DM._Base("val", "r8")
    idx = sample_indices(dataset, N_SAMPLES)
    with np.load(path) as saved:
        if len(idx) != N_SAMPLES or not np.array_equal(saved["idx"], idx):
            raise RuntimeError("Saved predictions do not match the probe's validation selection")
        predictions = torch.from_numpy(saved["depth"])
    if predictions.shape != (N_SAMPLES, 1, DM.H, DM.W) or not predictions.isfinite().all():
        raise RuntimeError("Expected 250 finite depth maps on the dataset's ERP grid")
    samples = [dataset.samples[i] for i in idx]
    audio, gt, model = collect(samples, dataset, predictions)

    reference = json.loads(REFERENCE.read_text())
    probe = reference["probe"][FEATURES]
    if reference["n_val_pairs"] != len(gt) or probe["yaw_sign"] != YAW_SIGN:
        raise RuntimeError("Reference probe result uses a different validation size or yaw sign")
    train_dataset = DM._Base("train", "r8")
    train_idx = sample_indices(train_dataset, reference["n_train_pairs"] // len(HEADINGS))
    train_samples = [train_dataset.samples[i] for i in train_idx]
    train_audio, train_gt, _ = collect(train_samples, train_dataset)
    if len(train_gt) != reference["n_train_pairs"]:
        raise RuntimeError("Expected the original probe's training sample count")
    _, ref_pred = ridge(train_audio, train_gt, audio, lam=RIDGE_LAM)
    ref_r2 = r2(gt, ref_pred)
    ref_spearman = spearman(gt, ref_pred)
    np.testing.assert_allclose(ref_r2[:2], probe["val_r2"], atol=5e-5, rtol=0)
    np.testing.assert_allclose(ref_spearman[:2], probe["val_spearman"], atol=5e-5, rtol=0)

    fit, test = samples[:N_FIT], samples[N_FIT:]
    fit_positions = {(scene, front // 4) for scene, front in fit}
    test_positions = {(scene, front // 4) for scene, front in test}
    sector = summarize(audio, gt[:, 2:], model[:, 2:])
    output = {
        "run": str(RUN),
        "checkpoint": "best",
        "split": "off3/val",
        "selection": "torch.randperm over _Base('val', 'r8'), generator seed 0, first 250 in order",
        "n_val_samples": len(samples),
        "n_val_pairs": len(gt),
        "heading_slots": list(HEADINGS),
        "yaw_sign": YAW_SIGN,
        "weighting": "cosine of ERP row-center latitude times GT valid mask for both maps",
        "batch_size": BATCH_SIZE,
        "autocast_dtype": "bfloat16",
        "ridge_split": {
            "fit_samples": len(fit),
            "test_samples": len(test),
            "fit_pairs": len(fit) * len(HEADINGS),
            "test_pairs": len(test) * len(HEADINGS),
            "order": "first 125 selected samples for fit, next 125 for test, all four pairs per sample",
            "scenes_in_both": sorted({scene for scene, _ in fit} & {scene for scene, _ in test}),
            "position_groups_in_both": len(fit_positions & test_positions),
            "audio_features": FEATURES,
            "lam": RIDGE_LAM,
        },
        "hemispheres": {
            "targets": reference["targets"],
            "reference_audio_probe": {"file": str(REFERENCE), "n_train_pairs": reference["n_train_pairs"], **probe},
            **summarize(audio, gt[:, :2], model[:, :2]),
        },
        "sectors": {
            "relative_azimuth_edges_deg": SECTOR_EDGES_DEG,
            "target": "weighted sector mean minus weighted whole-image mean, computed per map",
            "reference_audio_probe": {
                "split": "off3 train to scene-disjoint val, same sample selection as phase_probe",
                "n_train_pairs": len(train_gt),
                "val_r2": ref_r2[2:].tolist(),
                "mean_val_r2": float(ref_r2[2:].mean()),
                "val_spearman": ref_spearman[2:],
                "mean_val_spearman": float(np.mean(ref_spearman[2:])),
            },
            **sector,
            "mean_model_readout_r2": float(np.mean(sector["model_readout_r2"])),
            "mean_model_readout_spearman": float(np.mean(sector["model_readout_spearman"])),
            "heldout_pairs_mean_r2": {k: float(np.mean(v)) for k, v in sector["heldout_pairs"].items()},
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
    path = args.predictions.resolve()
    if path.suffix != ".npz":
        parser.error("predictions must end in .npz")
    os.chdir(REPO)
    expected_devices = ("4", "5") if args.stage == "infer" else ("",)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in expected_devices:
        parser.error(f"{args.stage} needs CUDA_VISIBLE_DEVICES in {expected_devices!r}")
    if os.environ.get("R0422_SPLIT", "off3") != "off3":
        parser.error("Expected the Replica off3 split used by phase_probe")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "infer":
        infer(path)
    else:
        score(path)


if __name__ == "__main__":
    main()
