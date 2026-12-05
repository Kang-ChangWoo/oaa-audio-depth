#!/usr/bin/env python3
"""Microphone-scaling figure (2..24 channels) from the micgain evaluations.

  python3 analysis/micgain_fig.py            -> analysis/figs/fig_micgain_scaling.png (+ .pdf)

Solid markers: runs trained to the full 40-epoch budget and evaluated on test
(comparison_0820/micgain_eval/compare.json). Hollow markers: runs whose training was interrupted
(best.pth from a partial LR schedule, comparison_0820/micgain_eval_partial/compare.json) — shown
for shape only, not citable. Dashed: best val MAE from the training log (all runs)."""
import os, re, json, glob
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
def load(p): return json.load(open(p)) if os.path.exists(p) else {}
full = load("comparison_0820/micgain_eval/compare.json"); part = load("comparison_0820/micgain_eval_partial/compare.json")
def ep_info(run):
    p = f"comparison_0820/logs/{run}.log"
    if not os.path.exists(p): return None, None
    T = open(p).read(); v = [float(m) for m in re.findall(r"val_MAE=([\d.]+)m", T)]
    ep = [int(m) for m in re.findall(r"\[ep (\d+)\]", T)]
    return (min(v) if v else None), ((max(ep) + 1) if ep else 0)
CH = list(range(2, 26, 2)); xs_f, ys_f, xs_p, ys_p, xs_v, ys_v, lab_p = [], [], [], [], [], [], []
for ch in CH:
    r = f"0820_mg_ours_m{ch}"; bv, ne = ep_info(r)
    if r in full: xs_f.append(ch); ys_f.append(full[r]["MAE"])
    elif r in part: xs_p.append(ch); ys_p.append(part[r]["MAE"]); lab_p.append(f"ep{ne}/40")
    if bv is not None: xs_v.append(ch); ys_v.append(bv)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(xs_v, ys_v, "--", color="0.6", lw=1.2, marker=".", label="best val MAE (log)")
ax.plot(xs_f, ys_f, "-o", color="C0", lw=1.8, label="test MAE — full 40-ep budget")
if xs_p:
    ax.scatter(xs_p, ys_p, facecolors="none", edgecolors="C3", s=60, lw=1.6, zorder=5, label="test MAE — training interrupted (not citable)")
    for x, y, l in zip(xs_p, ys_p, lab_p): ax.annotate(l, (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7, color="C3")
ax.axvline(8, color="0.85", lw=1); ax.text(8.1, ax.get_ylim()[1] if False else max(ys_v + ys_f) , "r8 rig", fontsize=8, color="0.5", va="top")
ax.set_xticks(CH); ax.set_xlabel("channels (2 per binaural heading; headings added in bisection order 0,180,90,270,30,...)")
ax.set_ylabel("MAE (m), Replica off3 test"); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("Microphone scaling — sslam+LLRD+conv-stem, hop 44, 100.7M params at every width", fontsize=10)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"analysis/figs/fig_micgain_scaling.{ext}", dpi=130)
print("full:", dict(zip(xs_f, [round(y, 4) for y in ys_f]))); print("partial:", dict(zip(xs_p, [round(y, 4) for y in ys_p]))); print("saved analysis/figs/fig_micgain_scaling.png")
