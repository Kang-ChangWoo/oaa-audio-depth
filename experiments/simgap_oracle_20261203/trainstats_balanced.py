#!/usr/bin/env python3
"""Scene-balanced per-frequency train statistics for the `std` conditions of simgap_oracle.py (Codex audit item 7).

The original `cw_realdata/_trainstats_data_0422_r8.npz` was accumulated from the first 21 batches of the (unshuffled)
train loader, i.e. 336 items that all belong to the first scene. This script takes every `--every`-th train item
(all 12 training scenes), accumulates the same statistic -- mean and std over (channel, time) per frequency bin of the
training STFT magnitude -- and writes `<out>` plus a JSON side file with the contributing scenes and item count.

  DATA_MODULE=data_0422 python3 experiments/simgap_oracle_20261203/trainstats_balanced.py --every 15 \
      --out cw_realdata/_trainstats_data_0422_r8_balanced.npz
"""
import os, sys, json, argparse, collections
ap = argparse.ArgumentParser(); ap.add_argument("--every", type=int, default=15); ap.add_argument("--out", required=True)
ap.add_argument("--nch", type=int, default=8); A = ap.parse_args()
os.environ.pop("REPLICA_SPEC_CACHE", None); os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.setdefault("R0422_SPLIT", "off3")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, torch
from core.data import get_data_module
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
DM = get_data_module(); tr = DM.loader("train", 1, False, 0, "r8").dataset
idx = list(range(0, len(tr), A.every)); scenes = collections.Counter(tr.samples[i][0] for i in idx)
mu = np.zeros(256); m2 = np.zeros(256); n = 0
for i in idx:
    v = tr[i]["spec"][:A.nch].numpy().transpose(0, 2, 1).reshape(-1, 256)       # (C*T, 256 freq)
    mu += v.sum(0); m2 += (v ** 2).sum(0); n += v.shape[0]
mu /= n; sd = np.sqrt(np.maximum(m2 / n - mu ** 2, 1e-12))
np.savez(A.out, mu=mu, sd=sd)
json.dump(dict(items=len(idx), every=A.every, scenes=dict(scenes), rows=n), open(A.out.replace(".npz", ".json"), "w"), indent=1)
old = os.path.join(REPO, "cw_realdata", "_trainstats_data_0422_r8.npz")
if os.path.exists(old):
    z = np.load(old); r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    print(f"vs original: corr(mu) {r(z['mu'], mu):.4f}  corr(sd) {r(z['sd'], sd):.4f}  mean|log mu ratio| {np.abs(np.log((mu + 1e-9) / (z['mu'] + 1e-9))).mean():.3f}  mean|log sd ratio| {np.abs(np.log((sd + 1e-9) / (z['sd'] + 1e-9))).mean():.3f}")
print(f"wrote {A.out}: {len(idx)} items from {len(scenes)} scenes, {n} (channel,time) rows")
