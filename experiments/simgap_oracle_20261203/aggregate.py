#!/usr/bin/env python3
"""Aggregate simgap_oracle.py outputs: table of MAE / AbsRel / bands per condition and model, degradation
fraction f = (MAE_cond - MAE_clean) / (MAE_prior - MAE_clean), and a bar figure.
  python3 experiments/simgap_oracle_20261203/aggregate.py <results_dir>"""
import os, sys, json, glob
import numpy as np
D = sys.argv[1]; J = {}
for fp in glob.glob(f"{D}/*.json"):
    j = json.load(open(fp)); J[(os.path.basename(j["run"]), j["cond"])] = j
if not J: sys.exit("no json yet")
prior = J.get(("oaa_r8_fin", "prior")) or J.get(("bat_r8_fin", "prior"))
CONDS = ["clean", "noise", "lp10k", "lp6k", "lp3k", "tdr1.4", "tdr9", "earmean", "combo2", "combo", "combo_hp", "hp", "chanshuffle"]
runs = sorted({r for r, _ in J if _ != "prior"})
print(f"prior (train-mean depth) MAE = {prior['MAE']:.4f}  AbsRel = {prior['AbsRel']:.4f}" if prior else "prior: pending")
L = ["run\tcond\tMAE\tAbsRel\tnear<3\tmid3-6\tfar>6\tf"]
F = {}
for r in runs:
    c0 = J.get((r, "clean"))
    for c in CONDS:
        j = J.get((r, c))
        if j is None: L.append(f"{r}\t{c}\tpending"); continue
        f = (j["MAE"] - c0["MAE"]) / (prior["MAE"] - c0["MAE"]) if (c0 and prior and prior["MAE"] > c0["MAE"]) else float("nan")
        F[(r, c)] = f
        L.append(f"{r}\t{c}\t{j['MAE']:.4f}\t{j['AbsRel']:.4f}\t{j['near<3']:.3f}\t{j['mid3-6']:.3f}\t{j['far>6']:.3f}\t{f:+.2f}")
open(f"{D}/summary.tsv", "w").write("\n".join(L) + "\n"); print("\n".join(L))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 4)); w = 0.38; x = np.arange(len(CONDS))
for i, r in enumerate(runs):
    ax.bar(x + (i - 0.5) * w, [F.get((r, c), np.nan) for c in CONDS], w, label=r)
ax.axhline(1, color="0.5", ls="--", lw=1); ax.text(len(CONDS) - 0.5, 1.02, "prior level", fontsize=8, ha="right", color="0.4")
ax.axhline(0, color="k", lw=.8); ax.set_xticks(x); ax.set_xticklabels(CONDS, rotation=20, fontsize=8)
ax.set_ylabel("degradation fraction f\n(MAE_cond − MAE_clean) / (MAE_prior − MAE_clean)"); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8)
ax.set_title("Sim-to-real gap oracle: measured real-recording deviations injected into Replica test IRs (n=120)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{D}/fig_simgap.png", dpi=120); print("saved", f"{D}/fig_simgap.png")
