"""Phase G. Use `score` for CUDA inference and `summarize` for CPU analysis.

NPZ pair_mae_m[image, start_slot, candidate_slot] uses the slots in heading_slots
on both heading axes, with NaN on the diagonal. All MAEs are in metres.
"""

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
RESULTS = EXPERIMENT / "results"
SPLITS = ("val", "test")
OFFSETS_DEG = (90, 180, 270)
BOOTSTRAP_SEED = 0
RESAMPLES = 10_000


def raw_path(run, split):
    return RESULTS / f"heading_select_{run.name}_{split}.npz"


def write_result(path, mode, write):
    # Publish only once the complete file has been flushed.
    with NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def score_split(torch, dm, split, batch_size, model, inp, poses, max_depth):
    from core.metrics import cos_lat

    channels = dm._CH["r8"]
    slots = sorted({slot for slot, _ in channels})
    dropped_channels = {
        (start, candidate): [i for i, (slot, _) in enumerate(channels)
                             if slot not in (start, candidate)]
        for start, candidate in combinations(slots, 2)
    }
    loader = dm.loader(split, batch_size, False, 4, "r8")
    n = len(loader.dataset)
    full = np.empty(n, dtype=np.float32)
    pair = np.full((n, len(slots), len(slots)), np.nan, dtype=np.float32)
    ids = []
    start_time = time.monotonic()

    with torch.inference_mode():
        for b in loader:
            spec = inp(b, len(channels), "r8", "cuda")
            gt = b["depth"].to("cuda") * max_depth
            weights = cos_lat(gt.shape[-2], "cuda").view(1, 1, -1, 1) * b["mask"].to("cuda")
            denom = weights.flatten(1).sum(1).clamp_min(1e-6)

            def mae(x):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(x, view_poses=poses)
                err = (pred.float() * max_depth - gt).abs()
                return (err * weights).flatten(1).sum(1) / denom

            scores = [mae(spec)]
            for drop in dropped_channels.values():
                masked = spec.clone()
                masked[:, drop] = 0
                scores.append(mae(masked))
            scores = torch.stack(scores).cpu().numpy()
            rows = slice(len(ids), len(ids) + len(b["idx"]))
            full[rows] = scores[0]
            # The two acquisition orders give the same input and fixed output frame.
            for (start, candidate), values in zip(dropped_channels, scores[1:]):
                pair[rows, start, candidate] = values
                pair[rows, candidate, start] = values
            ids.extend(b["idx"].tolist())
            if len(ids) % 100 == 0 or len(ids) == n:
                print(f"  {split}: {len(ids)}/{n} images, {time.monotonic() - start_time:.1f}s",
                      flush=True)

    if ids != list(range(n)) or not np.isfinite(full).all() or not np.isfinite(
        pair[:, ~np.eye(len(slots), dtype=bool)]
    ).all():
        raise RuntimeError(f"Incomplete or non-finite scores for {split}")
    scenes, front_steps = zip(*loader.dataset.samples)
    return dict(idx=np.asarray(ids, dtype=np.int32), scene=np.asarray(scenes),
                front_step=np.asarray(front_steps, dtype=np.int16),
                heading_slots=np.asarray(slots, dtype=np.int8),
                pair_mae_m=pair, four_heading_mae_m=full)


def score(runs, batch_size):
    sys.path.insert(0, str(REPO))
    import torch
    from core.data import get_data_module
    from _inp import load, prepare

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dm = get_data_module()
    if dm.__name__ != "data_0422":
        raise ValueError("Phase G requires DATA_MODULE=data_0422")
    for run in runs:
        print(f"{run.name}: loading best.pth", flush=True)
        model, mode, nch, kind, poses, ckpt = load(run, dm, "best", "cuda")
        args = ckpt["args"]
        if (mode, nch, kind) != ("r8", 8, "spec") or args.get("pair_feat") not in (None, "none"):
            raise ValueError(f"{run.name} must use eight plain spectrogram channels")
        inp = prepare(dm, args)
        for split in SPLITS:
            raw = score_split(torch, dm, split, batch_size, model, inp, poses,
                              args.get("max_depth", 10.0))
            dst = raw_path(run, split)
            write_result(dst, "wb", lambda f: np.savez_compressed(f, seed=args["seed"], **raw))
            print(f"Saved {dst.relative_to(REPO)}", flush=True)
        del model, ckpt


def to_relative_offsets(pair):
    starts = np.arange(len(OFFSETS_DEG) + 1)
    candidates = (starts[:, None] + np.arange(1, len(starts))) % len(starts)
    return pair[:, starts[:, None], candidates].astype(np.float64)


def paired_intervals(differences):
    """Resample whole images, keeping both contrasts and all starts paired."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(differences)
    boot = np.empty((RESAMPLES, *differences.shape[1:]))
    for first in range(0, RESAMPLES, 256):
        stop = min(first + 256, RESAMPLES)
        indices = rng.integers(0, n, size=(stop - first, n))
        boot[first:stop] = differences[indices].mean(axis=1)
    return np.quantile(boot, (0.025, 0.975), axis=0)


def summarize_split(raw, costs, val_best, val_shared_best, split):
    oracle_choice = costs.argmin(axis=-1)
    best = costs[:, np.arange(len(val_best)), val_best]
    oracle = costs.min(axis=-1)
    random = costs.mean(axis=-1)
    policies = dict(random=random, farthest=costs[..., 1], best_fixed=best, oracle=oracle)
    policies.update({f"fixed_+{deg}": costs[..., i] for i, deg in enumerate(OFFSETS_DEG)})
    per_start = np.stack(list(policies.values()), axis=-1)
    mae = np.concatenate((per_start, per_start.mean(axis=1, keepdims=True)), axis=1).mean(axis=0)

    by_start = np.stack((best - oracle, random - best), axis=-1)
    shared_best = costs[..., val_shared_best]
    shared = np.stack((shared_best - oracle, random - shared_best), axis=-1).mean(axis=1)
    differences = np.concatenate((by_start, by_start.mean(axis=1, keepdims=True),
                                  shared[:, None, :]), axis=1)
    ci = paired_intervals(differences)
    scenes = raw["scene"]
    scene_masks = {str(scene): scenes == scene for scene in np.unique(scenes)}

    def row(column, policy_means, choice_differs):
        result = {"mean_mae_m": {key: float(value) for key, value in zip(policies, policy_means)}}
        for i, contrast in enumerate(("best_fixed_minus_oracle", "random_minus_best_fixed")):
            result[contrast] = {
                "mean_m": float(differences[:, column, i].mean()),
                "ci95_m": ci[:, column, i].tolist(),
            }
        result["best_fixed_minus_oracle_by_scene"] = {
            scene: {"n_images": int(in_scene.sum()),
                    "mean_m": float(differences[in_scene, column, 0].mean())}
            for scene, in_scene in scene_masks.items()
        }
        if split == "test":
            result["oracle_choice_differs_fraction"] = float(choice_differs.mean())
        return result

    n_starts = len(val_best)
    differs = oracle_choice != val_best
    pooled = row(n_starts, mae[n_starts], differs.mean(axis=1))
    # Also expose the pooled policy constrained to use one common offset at every start.
    shared_mae = {name: values.mean() for name, values in policies.items()}
    shared_mae["best_fixed"] = shared_best.mean()
    pooled_shared = row(n_starts + 1, shared_mae.values(), oracle_choice != val_shared_best)
    return {
        "n_images": len(costs),
        "four_heading_mae_m": float(raw["four_heading_mae_m"].mean(dtype=np.float64)),
        "by_start_slot": {
            str(slot): row(i, mae[i], differs[:, i]) for i, slot in enumerate(raw["heading_slots"])
        },
        "pooled": pooled,
        "pooled_single_offset": pooled_shared,
    }


def summarize(runs):
    summary = {
        "data_module": "data_0422",
        "checkpoint": "best",
        "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED,
                      "unit": "image", "method": "percentile", "confidence": 0.95},
        "offset_tie_break_deg": list(OFFSETS_DEG),
        "pooling": "Equal weight over starts within each image. Pooled best-fixed uses the "
                   "validation-selected offset for each start. Pooled single offset uses one "
                   "common offset selected on validation across all starts.",
        "by_seed": {},
    }
    for run in runs:
        with np.load(raw_path(run, "val")) as val, np.load(raw_path(run, "test")) as test:
            seed = int(val["seed"])
            if seed != int(test["seed"]) or not np.array_equal(val["heading_slots"], test["heading_slots"]):
                raise ValueError(f"Mismatched validation and test scores for {run.name}")
            val_costs = to_relative_offsets(val["pair_mae_m"])
            val_best = val_costs.mean(axis=0).argmin(axis=-1)
            val_shared_best = val_costs.mean(axis=(0, 1)).argmin()
            summary["by_seed"][str(seed)] = {
                "run": run.name,
                "val_best_fixed_offset_deg_by_start_slot": {
                    str(slot): OFFSETS_DEG[i] for slot, i in zip(val["heading_slots"], val_best)
                },
                "val_best_fixed_single_offset_deg": OFFSETS_DEG[val_shared_best],
                "val": summarize_split(val, val_costs, val_best, val_shared_best, "val"),
                "test": summarize_split(test, to_relative_offsets(test["pair_mae_m"]),
                                        val_best, val_shared_best, "test"),
            }
    dst = RESULTS / "heading_select_summary.json"
    write_result(dst, "w", lambda f: f.write(json.dumps(summary, indent=2, allow_nan=False) + "\n"))
    print(f"Saved {dst.relative_to(REPO)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    scoring = sub.add_parser("score")
    scoring.add_argument("--batch-size", type=int, choices=(2, 3, 4), default=4)
    for cmd in (scoring, sub.add_parser("summarize")):
        cmd.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "score":
        score(args.runs, args.batch_size)
    else:
        summarize(args.runs)


if __name__ == "__main__":
    main()
