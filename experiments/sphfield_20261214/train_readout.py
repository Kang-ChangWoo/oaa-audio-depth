"""Train a single T1 read-out, with a fixed optimiser schedule and last weights."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.sphfield_20261214"

from core.metrics import cos_lat, depth_loss
from train_oaa import _seed_worker
from .readout import ARMS, DepthModel, count_params, load_reference, make_readout

BATCH_SIZE = 12
SEED = 0
LR = 5e-4


def configure_determinism():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)


def run_name(arm):
    return f"sphT1_{arm}_s0"


def train_step(model, batch, optimizer, params, device, loss_kind, wlat, aux_l2):
    spec = batch["spec"].to(device, non_blocking=True)
    gt, mask = batch["depth"].to(device), batch["mask"].to(device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = model(spec)
    if not torch.isfinite(pred).all():
        return None
    loss = depth_loss(pred, gt, mask, loss_kind, wlat, aux_l2)
    if loss is None:
        return None
    loss.backward()
    if not torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.0)):
        return None
    optimizer.step()
    return float(loss.detach())


def save_run(directory, model, record):
    temp = directory / "last.pth.tmp"
    torch.save({"state_dict": model.readout.state_dict(), "args": record["args"]}, temp)
    temp.replace(directory / "last.pth")
    summary = directory / "train_done.json.tmp"
    with summary.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    summary.replace(directory / "train_done.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--max-steps", type=int, help="limit optimiser steps for timing")
    parser.add_argument("--run-name", help="scratch run name beginning with timing_")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    opts = parser.parse_args()
    if opts.epochs < 1 or (opts.max_steps is not None and not 0 < opts.max_steps <= opts.epochs * 400):
        parser.error("epochs must be positive; max-steps must lie inside the schedule")
    if opts.max_steps is None:
        if opts.run_name:
            parser.error("custom run names are for timing runs")
        name = run_name(opts.arm)
    else:
        name = opts.run_name or f"timing_{opts.arm}_s0"
        if not re.fullmatch("timing_[A-Za-z0-9_-]+", name):
            parser.error("timing run names must start with timing_")
    root = Path(os.environ["OUT_DIR"])
    directory = root / name
    if directory.exists() or directory.is_symlink():
        parser.error(f"run directory already exists: {directory}")

    configure_determinism()
    device = torch.device(opts.device)
    frozen, dm, ref_args, digest = load_reference(device)
    # Reference reconstruction consumes RNG draws; make read-out seed independent of it.
    torch.manual_seed(SEED)
    readout = make_readout(dm, ref_args, opts.arm).to(device)
    model = DepthModel(frozen, readout).train()
    params = list(readout.parameters())
    workers = ref_args["num_workers"]
    train = dm.loader("train", BATCH_SIZE, True, workers, "r8",
                      worker_init_fn=_seed_worker, generator=torch.Generator().manual_seed(SEED))
    scenes = Counter(scene for scene, _ in train.dataset.samples)
    if len(scenes) != 12 or set(scenes.values()) != {400} or len(train) != 400:
        raise RuntimeError(f"incomplete Replica off3 train split: {dict(scenes)}")

    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=ref_args["wd"])
    warm = len(train)
    horizon = opts.epochs * len(train)

    def lr_ratio(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, horizon - warm)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_ratio)
    wlat = cos_lat(dm.H, device).view(1, 1, dm.H, 1)
    max_steps = opts.max_steps or horizon
    args = {"arm": opts.arm, "epochs": opts.epochs, "max_steps": opts.max_steps, "run_name": name,
            "device": opts.device, "reference_sha256": digest, "reference_args": ref_args,
            "split": "off3", "data_mode": "r8", "nviews": 8, "num_workers": workers,
            "seed": SEED, "deterministic": True, "seed_python_rng": True,
            "batch_size": BATCH_SIZE, "lr": LR, "wd": ref_args["wd"], "warmup_ep": 1,
            "depth_loss": ref_args["depth_loss"], "aux_l2": ref_args["aux_l2"],
            "subset_aug": False, "vdrop_p": 0.0}
    directory.mkdir(parents=True, exist_ok=False)
    print(f"{name}: {count_params(readout):,} parameters, {max_steps} steps / {horizon}", flush=True)
    steps = 0
    skipped = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(opts.epochs):
        total_loss, epoch_steps = 0.0, 0
        for batch in train:
            loss = train_step(model, batch, optimizer, params, device,
                              args["depth_loss"], wlat, args["aux_l2"])
            scheduler.step()
            if loss is None:
                skipped += 1
                print(f"skipped batch {epoch_steps + skipped} in epoch {epoch + 1}", flush=True)
                continue
            total_loss += loss
            steps += 1
            epoch_steps += 1
            if opts.max_steps and steps % 25 == 0:
                elapsed = time.perf_counter() - start
                print(f"{steps}/{max_steps} optimiser steps, {elapsed / steps:.3f} s/step", flush=True)
            if steps == max_steps:
                break
        if epoch_steps:
            print(f"epoch {epoch + 1}: {epoch_steps} steps, train loss {total_loss / epoch_steps:.6f}",
                  flush=True)
        if steps == max_steps:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if steps != max_steps or (opts.max_steps is None and skipped):
        raise RuntimeError(f"registered step count missed: {steps}/{max_steps}, {skipped} skipped")

    save_run(directory, model, {"args": args, "steps": steps, "steps_per_epoch": len(train),
                               "skipped_batches": skipped, "params": count_params(readout),
                               "seconds": seconds, "seconds_per_step": seconds / steps,
                               "peak_cuda_bytes": (torch.cuda.max_memory_allocated()
                                                   if device.type == "cuda" else None)})
    print(f"{name}: {seconds / steps:.4f} s/step over {steps} steps", flush=True)


if __name__ == "__main__":
    main()
