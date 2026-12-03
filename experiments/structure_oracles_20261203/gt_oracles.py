#!/usr/bin/env python3
"""GT-only structure oracles on the Replica test split (no model): how much MAE is explained by knowing
  prior  : the train-mean depth map
  scalar : one number per image (its true mean depth), applied to the prior's shape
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
prior = torch.stack([dep(tr[i])[0] for i in range(0, len(tr), max(1, len(tr) // 300))]).mean(0) * MD
accs = {k: MetricAccumulator("cpu") for k in ("prior", "scalar", "rows", "cols")}
for i in range(0, len(te), A.every):
    g, m = dep(te[i]); g = g * MD; mb = m.bool(); gm = g[mb].mean()
    P = {"prior": prior, "scalar": prior * (gm / prior.mean())}
    r = torch.nan_to_num(torch.where(mb, g, torch.nan).nanmean(dim=2, keepdim=True), nan=float(gm)); P["rows"] = r.expand_as(g)
    c = torch.nan_to_num(torch.where(mb, g, torch.nan).nanmean(dim=1, keepdim=True), nan=float(gm)); P["cols"] = c.expand_as(g)
    for k, p in P.items(): accs[k].update(p.unsqueeze(0), g.unsqueeze(0), m.unsqueeze(0))
print(f"n={len(range(0, len(te), A.every))}  " + "  ".join(f"{k}: MAE {accs[k].result()['MAE']:.4f}" for k in accs))
