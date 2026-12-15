"""Fit the coarse correction and select its regularisation on validation only."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments.sphfield_20261214.score_readout import TEST_TOLERANCE_M
from .echo_features import output_root, write_json
from .forward import ARMS, DELTA_GRID, SEED, corrected_depth, make_model, misfit, resize_depth
from .predict import Targets, WORKERS, depth_batches, image_mae
from .train import BATCH, EPOCHS, delta_zeros, read_echo, read_index, settings

FIT_BATCH, STEPS, FIT_LR = 64, 60, 0.02
LAMBDA_MULTIPLIERS = (0.1, 1.0, 10.0)
OUTCOMES = ("corrected", "E-shuf", "S-dirshuf", "C-gen")


def partner_indices(samples):
    """Seeded derangement of positions within each scene, keeping the front yaw."""
    groups = {}
    for i, (scene, front) in enumerate(samples):
        groups.setdefault(scene, {}).setdefault(front // 4, {})[front % 4] = i
    rng = np.random.default_rng(SEED)
    partners = np.empty(len(samples), dtype=np.int64)
    for positions in groups.values():
        if len(positions) < 2 or any(set(yaws) != {0, 1, 2, 3} for yaws in positions.values()):
            raise ValueError("need complete four-heading groups at distinct positions")
        order = rng.permutation(sorted(positions)).tolist()
        for a, b in zip(order, order[1:] + order[:1], strict=True):
            a, b = positions[a], positions[b]
            for yaw in a:
                partners[a[yaw]] = b[yaw]
    return torch.from_numpy(partners)


def correct(model, d0, echo, strength, steps=STEPS):
    """Inputs contain only a frozen prediction, the measured echo and a train-scaled lambda."""
    delta = delta_zeros(d0)
    opt = torch.optim.Adam([delta], lr=FIT_LR)
    ear = model.ear_power().detach()
    for step in range(steps):
        loss = misfit(model(corrected_depth(d0, delta), ear), echo)
        penalty = delta.square().mean((1, 2, 3))
        delta.grad, = torch.autograd.grad((loss + strength * penalty).sum(), delta)
        opt.step()
        if step == 0:
            first = delta.detach().clone()
    return delta.detach(), first


def batched_correct(model, d0, echo, strength):
    pairs = [correct(model, x, y, strength)
             for x, y in zip(d0.split(FIT_BATCH), echo.split(FIT_BATCH), strict=True)]
    return tuple(torch.cat(items).cpu() for items in zip(*pairs, strict=True))


def load_models(cache, index, device, smoke=False):
    models, records = {}, {}
    for arm in ARMS:
        record = torch.load(cache / f"{arm}.pth", map_location="cpu", weights_only=True)
        expected_steps = 2 if smoke else EPOCHS * math.ceil(len(index["samples"]["train"]) / BATCH)
        if (record["arm"] != arm or record["smoke"] != smoke or record["seed"] != SEED
                or record["steps"] != expected_steps
                or record["checkpoint_sha256"] != index["checkpoint_sha256"]):
            raise ValueError(f"incomplete or mismatched {arm} training")
        model = make_model(arm, index["max_depth"])
        model.load_state_dict(record.pop("weights"))
        models[arm] = model.to(device).requires_grad_(False).eval()
        records[arm] = record
    return models, records


def load_targets(dm, split, samples):
    dataset = Targets(dm, split, samples)
    batches = DataLoader(dataset, batch_size=FIT_BATCH // 4, num_workers=WORKERS)
    depth, mask = [], []
    for batch in batches:
        depth.append(batch["depth"])
        mask.append(batch["mask"])
    return torch.cat(depth), torch.cat(mask)


def fit_inputs(cache, split, index, device):
    echo = read_echo(cache, split, device)
    d0 = torch.cat([resize_depth(batch.float()) for _, batch in depth_batches(cache, split)])
    if len(d0) != len(echo) or len(d0) != len(index["samples"][split]):
        raise ValueError(f"incomplete {split} prediction or echo cache")
    return d0.to(device), echo


@torch.no_grad()
def score_depths(batches, gt, mask, max_depth, device, corrections):
    scores = {"d0": [], **{name: [] for name in corrections}}
    for start, base in batches:
        end = start + len(base)
        base = base.to(device=device, dtype=torch.float32)
        target, valid = gt[start:end].to(device), mask[start:end].to(device)
        scores["d0"].extend(image_mae(base, target, valid, max_depth).tolist())
        for name, delta in corrections.items():
            pred = corrected_depth(base, delta[start:end].to(device))
            scores[name].extend(image_mae(pred, target, valid, max_depth).tolist())
    if any(len(values) != len(gt) for values in scores.values()):
        raise ValueError("incomplete depth scores")
    return scores


@torch.no_grad()
def val_echo_checks(model, d0, echo, gt, partner):
    # gt is already filled with d0 at invalid pixels, as in training. Gates and description only.
    device = d0.device
    gt = gt.to(device)
    ear = model.ear_power()
    err, baseline, wins, real, shuffled = d0.new_zeros(5)
    for start in range(0, len(d0), FIT_BATCH):
        end = start + FIT_BATCH
        target, other_echo = echo[start:end], echo[partner[start:end]]
        right = model(gt[start:end], ear)
        wrong = model(gt[partner[start:end]], ear)
        predicted = model(d0[start:end], ear)
        right_loss = misfit(right, target)
        err = err + (right[0] - target).square().sum()
        baseline = baseline + (model.train_mean - target).square().sum()
        wins = wins + (right_loss < misfit(wrong, target)).sum()
        real = real + (right_loss < misfit(predicted, target)).sum()
        shuffled = shuffled + (misfit(right, other_echo) < misfit(predicted, other_echo)).sum()
    skill = float(1 - err / baseline)
    return (skill if math.isfinite(skill) else None, float(wins) / len(d0),
            {"gt_better_than_d0_real": float(real) / len(d0),
             "gt_better_than_d0_shuffled": float(shuffled) / len(d0)})


@torch.no_grad()
def step_cosines(first, batches, gt, mask, device):
    values = []
    for start, base in batches:
        end = start + len(base)
        target, valid = gt[start:end].to(device), mask[start:end].to(device)
        base = base.to(device=device, dtype=torch.float32)
        log_ratio = (target.clamp_min(1e-6).log() - base.clamp_min(1e-6).log()) * valid
        support = F.adaptive_avg_pool2d(valid, DELTA_GRID)
        direction = F.adaptive_avg_pool2d(log_ratio, DELTA_GRID) / support.clamp_min(1e-6)
        step = first[start:end].to(device) * (support > 0)
        informative = (direction.flatten(1).norm(dim=1) > 0) & (step.flatten(1).norm(dim=1) > 0)
        cosine = F.cosine_similarity(step.flatten(1), direction.flatten(1))
        values.extend(cosine[informative].tolist())
    return {"n": len(values), "mean": sum(values) / len(values) if values else None}


def controls(models, d0, echo, partner, strength):
    with torch.no_grad():
        generic = torch.cat([models["C-gen"](depth, measured)
                             for depth, measured in zip(d0.split(FIT_BATCH), echo.split(FIT_BATCH),
                                                        strict=True)]).cpu()
    return {"E-shuf": batched_correct(models["S"], d0, echo[partner], strength)[0],
            "S-dirshuf": batched_correct(models["S-dirshuf"], d0, echo, strength)[0],
            "C-gen": generic}


def save_corrections(cache, split, corrections):
    if not all(torch.isfinite(delta).all() for delta in corrections.values()):
        raise ValueError("nonfinite correction")
    with (cache / f"delta_{split}.npz").open("xb") as stream:
        np.savez(stream, **{name: value.numpy() for name, value in corrections.items()})


def fit(cache, index, models, records):
    import data_0422 as dm

    device = "cuda"
    val_samples = index["samples"]["val"]
    partner = partner_indices(val_samples).to(device)
    d0, echo = fit_inputs(cache, "val", index, device)
    batches = lambda: depth_batches(cache, "val")
    gt, mask = load_targets(dm, "val", val_samples)
    seen = score_depths(batches(), gt, mask, index["max_depth"], device, {})["d0"]
    archive = Path(os.environ["REF_CKPT"]).parent
    expected = json.loads((archive / "perimage_val_best.json").read_text())
    mean = sum(seen) / len(seen)
    difference = abs(mean - expected["mae_m"])
    filled = torch.cat([resize_depth(torch.where(mask[start:start + len(base)].bool(),
                                                  gt[start:start + len(base)], base.float()))
                        for start, base in batches()])
    skill, accuracy, descriptive = val_echo_checks(models["S"], d0, echo, filled, partner)
    gates = {
        "a": {"passed": (expected["idx"] == list(range(len(seen))) and expected["n"] == len(seen)
                         and difference <= TEST_TOLERANCE_M),
              "val_mae_m": mean, "archived_val_mae_m": expected["mae_m"], "abs_diff_m": difference,
              "tolerance_m": TEST_TOLERANCE_M},
        "b": {"passed": skill is not None and skill >= 0.30,
              "explained_variance": skill, "minimum": 0.30},
        "c": {"passed": accuracy >= 0.90, "correct_position_fraction": accuracy, "minimum": 0.90},
    }
    scale = records["S"]["lambda_scale"]
    report = {"gates": gates, "descriptive_val": descriptive, "train": records, "lambda_scale": scale}
    if not all(gate["passed"] for gate in gates.values()):
        write_json(cache / "fit.json", report)
        return

    strengths = [factor * scale for factor in LAMBDA_MULTIPLIERS]
    candidates, first = {}, {}
    for strength in strengths:
        candidates[strength], first[strength] = batched_correct(models["S"], d0, echo, strength)
    scored = score_depths(batches(), gt, mask, index["max_depth"], device, candidates)
    means = [sum(scored[strength]) / len(gt) for strength in strengths]
    choice = min(range(len(strengths)), key=means.__getitem__)
    strength = strengths[choice]
    report.update({"lambda_candidates": strengths, "lambda_val_mae_m": means, "lambda": strength,
                   "fit_steps": STEPS, "fit_lr": FIT_LR, "fit_batch": FIT_BATCH})
    descriptive["first_step_cosine"] = step_cosines(first[strength], batches(), gt, mask, device)
    val_deltas = {"corrected": candidates[strength], **controls(models, d0, echo, partner, strength)}
    save_corrections(cache, "val", val_deltas)

    # No held-out targets enter this call. Each test arm has one correction at the val choice.
    d0, echo = fit_inputs(cache, "test", index, device)
    partner = partner_indices(index["samples"]["test"]).to(device)
    test_deltas = {"corrected": batched_correct(models["S"], d0, echo, strength)[0],
                   **controls(models, d0, echo, partner, strength)}
    save_corrections(cache, "test", test_deltas)
    write_json(cache / "fit.json", report)


def smoke_fit(cache, models, records):
    d0 = next(depth_batches(cache, "train"))[1][0].float()[:2]
    echo = read_echo(cache, "train", "cpu")[:len(d0)]
    fixed, first = correct(models["S"], d0, echo, records["S"]["lambda_scale"], steps=2)
    if not torch.isfinite(fixed).all() or torch.equal(fixed, first):
        raise RuntimeError("train smoke correction did not complete both steps")
    print("CPU correction smoke: 2 optimizer steps on 2 cached train images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    if opts.smoke and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' for the CPU smoke run")
    cache = output_root() / "echofit_cache"
    settings()
    index = read_index(cache, opts.smoke)
    models, records = load_models(cache, index, "cpu" if opts.smoke else "cuda", opts.smoke)
    if opts.smoke:
        smoke_fit(cache, models, records)
    else:
        fit(cache, index, models, records)


if __name__ == "__main__":
    main()
