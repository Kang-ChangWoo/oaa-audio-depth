"""Diagnostics for method D (justification bar iii): is the acoustic range support q an
uncertain OBSERVATION of geometry, or a free code?

For one D checkpoint on a split, per 16x32 direction cell:
  - entropy of q vs the cell's depth error (Spearman; positive = uncertainty predicts error);
  - total-variation distance between q and the ground-truth support, and between q and the
    ground-truth support low-passed to angular sigma s (cells). The s that minimises it is the
    EFFECTIVE ANGULAR RESOLUTION of the acoustic evidence (s = 1e6: direction-free range profile).
GT support is used only here, never as a training signal.

  DATA_MODULE=data_0422 CUDA_VISIBLE_DEVICES=<n> python experiments/geoprior_20261208/d_diag.py \
      --run comparison_geoprior/<D run> [--ckpt best] [--split val]
"""
import os, sys, json, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE); os.chdir(REPO)
import torch
import torch.nn.functional as F
from core.data import get_data_module
from core.ckpt import load_run
from range_support import depth_to_support, angular_blur


def _spearman(x, y):
    rx = x.argsort().argsort().double(); ry = y.argsort().argsort().double()
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    DM = get_data_module()
    model, dmode, nch, kind, poses, ck = load_run(a.run, DM, a.ckpt, "cuda")
    K = ck["args"]["range_evidence"]; assert K > 0, "not a D run"
    geo = ck["args"].get("geo_dec_init") or ""
    spacing = "tof"
    if geo and os.path.exists(geo):
        spacing = torch.load(geo, map_location="cpu", weights_only=False)["args"].get("spacing", "tof")
    md = ck["args"].get("max_depth", 10.0)
    sigs = [0.0, 1, 2, 4, 8, 1e6]
    ent, err, tv = [], [], {s: [] for s in sigs}
    with torch.no_grad():
        for b in DM.loader(a.split, int(os.environ.get("EVAL_BS", 8)), False, 5, dmode):
            x = b["spec"][:, :nch].cuda(); gt = b["depth"].cuda(); mk = b["mask"].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                P = (model(x, view_poses=poses) if poses is not None else model(x)).float()
            q = model.last_q.transpose(1, 2).reshape(x.size(0), K, 16, 32).float()
            e = F.avg_pool2d((P - gt).abs() * mk, 16) / F.avg_pool2d(mk, 16).clamp_min(1e-6) * md
            ent.append(-(q * q.clamp_min(1e-9).log()).sum(1).flatten().cpu()); err.append(e.flatten().cpu())
            g = depth_to_support(gt, mk, K, spacing=spacing)
            for s in sigs:
                gs = g if s == 0 else angular_blur(g, *(torch.full((g.size(0),), float(s), device=g.device),) * 2)
                tv[s].append(0.5 * (q - gs).abs().sum(1).mean((1, 2)).cpu())
    ent = torch.cat(ent); err = torch.cat(err)
    out = {"run": a.run, "ckpt": a.ckpt, "split": a.split, "K": K, "spacing": spacing,
           "spearman_entropy_vs_cell_error": _spearman(ent, err),
           "mean_entropy_nats": float(ent.mean()), "max_entropy_nats": float(torch.tensor(float(K)).log()),
           "tv_to_gt_support_by_ang_sigma_cells": {f"{s:g}": float(torch.cat(v).mean()) for s, v in tv.items()}}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(a.run, f"d_diag_{a.split}_{a.ckpt}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
