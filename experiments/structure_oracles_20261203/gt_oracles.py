#!/usr/bin/env python3
"""GT-only structure oracles on the Replica test split (no model): how much MAE is explained by knowing
  prior  : the train-mean depth map
  scalar : one number per image (its true mean depth), applied to the prior's shape (plain masked mean vs unmasked prior mean, original)
  scalar_cw : same, but the valid-pixel cos-latitude-weighted means of GT and prior are matched (audit #12)
  scalar_lin: train-fitted scalar-conditioned prior -- per-pixel affine regression depth(x) = a(x) + b(x) * mean_depth
              fitted on 300 training images, evaluated with the test image's true (valid, cos-weighted) mean (audit #12)
  rows   : the true per-elevation mean profile (floor/ceiling distances, no azimuth structure)
  cols   : the true per-azimuth mean profile (horizontal layout, no elevation structure)
Used to interpret the channel-permutation control of ../simgap_oracle_20261203 (what a model can know without
the channel-to-pose assignment).  DATA_MODULE=data_0422 python3 experiments/structure_oracles_20261203/gt_oracles.py [--every 10]"""
import sys, os, argparse, numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, REPO); os.chdir(REPO)
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.setdefault("R0422_SPLIT", "off3")
import data_0422 as D
from core.metrics import MetricAccumulator
ap = argparse.ArgumentParser(); ap.add_argument("--every", type=int, default=1); A = ap.parse_args()
tr = D._index("train"); te = D._index("test"); MD = D.MAX_DEPTH
dep = lambda s: D._load_depth(f"{D.ROOT}/{s[0]}/erp_depth/erp_depth_{s[1]:03d}.npy")
from core.metrics import cos_lat
TR = [dep(tr[i]) for i in range(0, len(tr), max(1, len(tr) // 300))]
prior = torch.stack([g for g, _ in TR]).mean(0) * MD
W = cos_lat(prior.shape[-2], "cpu").view(-1, 1)
def cwmean(x, mb):
    w = W.expand_as(x[0]) * mb[0]; return float((x[0] * w).sum() / w.sum().clamp_min(1e-6))
# train-fitted scalar-conditioned prior: per-pixel least squares of depth on the image's valid cos-weighted mean depth
S = torch.tensor([cwmean(g * MD, m.bool()) for g, m in TR]); Gs = torch.stack([g for g, _ in TR]) * MD
sm = S.mean(); b_px = ((S - sm).view(-1, 1, 1, 1) * (Gs - Gs.mean(0))).sum(0) / ((S - sm) ** 2).sum(); a_px = Gs.mean(0) - b_px * sm
accs = {k: MetricAccumulator("cpu") for k in ("prior", "scalar", "scalar_cw", "scalar_lin", "rows", "cols")}
for i in range(0, len(te), A.every):
    g, m = dep(te[i]); g = g * MD; mb = m.bool(); gm = g[mb].mean(); gcw = cwmean(g, mb)
    P = {"prior": prior, "scalar": prior * (gm / prior.mean()), "scalar_cw": prior * (gcw / cwmean(prior, mb)), "scalar_lin": (a_px + b_px * gcw).clamp_min(0)}
    r = torch.nan_to_num(torch.where(mb, g, torch.nan).nanmean(dim=2, keepdim=True), nan=float(gm)); P["rows"] = r.expand_as(g)
    c = torch.nan_to_num(torch.where(mb, g, torch.nan).nanmean(dim=1, keepdim=True), nan=float(gm)); P["cols"] = c.expand_as(g)
    for k, p in P.items(): accs[k].update(p.unsqueeze(0), g.unsqueeze(0), m.unsqueeze(0))
print(f"n={len(range(0, len(te), A.every))}  " + "  ".join(f"{k}: MAE {accs[k].result()['MAE']:.4f}" for k in accs))
