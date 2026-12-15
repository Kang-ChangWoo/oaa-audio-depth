"""Train each registered arm using only the train cache."""
import argparse
import json
import os

import numpy as np
import torch
from torch.nn import functional as F

from .echo_features import output_root
from .forward import ARMS, DELTA_GRID, SEED, corrected_depth, make_model, misfit, parameter_count
from .predict import depth_batches

BATCH, EPOCHS, LR = 32, 16, 0.002
PERTURB_STD = 0.10


def settings():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


def read_index(cache, smoke):
    index = json.loads((cache / "index.json").read_text())
    if index["smoke"] != smoke:
        raise ValueError("smoke caches and registered runs cannot be mixed")
    index["samples"] = {split: [tuple(sample) for sample in samples]
                        for split, samples in index["samples"].items()}
    return index


def read_echo(cache, split, device):
    return torch.from_numpy(np.load(cache / f"echo_{split}.npy", allow_pickle=False)).to(
        device=device, dtype=torch.float32)


def delta_zeros(d0):
    return d0.new_zeros(len(d0), 1, *DELTA_GRID).requires_grad_(True)


def lambda_scale(model, d0, echo, batch_size):
    """Match the RMS echo gradient to the L2 gradient at delta RMS 0.10, on train."""
    model.requires_grad_(False).eval()
    total, elements = 0.0, 0
    ear = model.ear_power()
    for depth, target in zip(d0.split(batch_size), echo.split(batch_size), strict=True):
        delta = delta_zeros(depth)
        loss = misfit(model(corrected_depth(depth, delta), ear), target).sum()
        gradient, = torch.autograd.grad(loss, delta)
        total += float(gradient.square().sum())
        elements += gradient.numel()
    return max(1e-6, (total / elements) ** 0.5 * (DELTA_GRID[0] * DELTA_GRID[1]) / (2 * PERTURB_STD))


def train(cache, arm, smoke):
    settings()
    index = read_index(cache, smoke)
    device = "cpu" if smoke else "cuda"
    d0, truth = torch.cat([batch for _, batch in depth_batches(cache, "train")], dim=1).to(
        device=device, dtype=torch.float32).unbind(0)
    echo = read_echo(cache, "train", device)
    if len(d0) != len(echo) or len(d0) != len(index["samples"]["train"]):
        raise ValueError("incomplete train cache")
    model = make_model(arm, index["max_depth"]).to(device)
    model.train_mean.copy_(echo.mean(0, keepdim=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    generator = torch.Generator().manual_seed(SEED)
    perturbations = torch.Generator().manual_seed(SEED)
    steps, epochs, batch_size = 0, (1 if smoke else EPOCHS), (12 if smoke else BATCH)
    for epoch in range(epochs):
        losses = []
        for ids in torch.randperm(len(d0), generator=generator).split(batch_size):
            ids = ids.to(device)
            target, measured = truth[ids], echo[ids]
            optimizer.zero_grad(set_to_none=True)
            if arm == "C-gen":
                perturb = torch.randn((len(ids), 1, *DELTA_GRID), generator=perturbations)
                synthetic = corrected_depth(target, perturb.to(device) * PERTURB_STD)
                result = corrected_depth(synthetic, model(synthetic, measured))
                loss = F.l1_loss(result, target)
            else:
                loss = misfit(model(target), measured).mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            steps += 1
        average = float(torch.stack(losses).mean())
        if not np.isfinite(average):
            raise ValueError("nonfinite train objective")
        print(f"{arm} epoch {epoch + 1}/{epochs} train loss {average:.5f}", flush=True)
    return {"weights": model.state_dict(), "arm": arm, "seed": SEED, "steps": steps,
            "epochs": epochs, "batch_size": batch_size, "lr": LR,
            "parameters": parameter_count(model), "smoke": smoke,
            "checkpoint_sha256": index["checkpoint_sha256"],
            "lambda_scale": lambda_scale(model, d0, echo, batch_size) if arm == "S" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    if opts.smoke and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' for the CPU smoke run")
    cache = output_root() / "echofit_cache"
    with (cache / f"{opts.arm}.pth").open("xb") as stream:
        result = train(cache, opts.arm, opts.smoke)
        torch.save(result, stream)
    print(f"{opts.arm}: {result['parameters']:,} parameters, {result['steps']} steps", flush=True)


if __name__ == "__main__":
    main()
