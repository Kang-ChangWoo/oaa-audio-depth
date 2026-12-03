#!/usr/bin/env python3
"""Rotation-equivariance oracle on paired real captures (GT-free test of scene reading).

A physical 45-degree rig rotation must roll the predicted ERP by 64 px (512 px = 360 deg) and
change nothing else. For every (dataset, model, channel mode, variant) and every scene pair
<scene> / <scene>_45rotated under cw_realdata/results_main5 this computes, on the horizon profile
(middle 16 rows): r at shifts {0, +-64, +-128, +-192, 256} with +-8 px slack (ray-lift grid is
16 px), r_rot = max(r(+64), r(-64)), r_null = best wrong shift, E = r_rot - r_null; full-map E;
similarity to the all-capture mean prediction (prior); and a cross-position negative control.

  python3 experiments/realdata_rotoracle_20261203/rot_equiv.py [--results cw_realdata/results_main5] [--out <dir>]
Writes rows.json, summary.tsv and fig_rot_equiv.png to --out (default: next to --results).
"""
import os, json, argparse, itertools, collections
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--results", default="cw_realdata/results_main5"); ap.add_argument("--out", default="")
A = ap.parse_args(); R = A.results; OUT = A.out or R; os.makedirs(OUT, exist_ok=True)
scenes = sorted({d[:-10] for d in os.listdir(R) if d.endswith("_45rotated")})
DS = ["replica", "mp3d"]; MODELS = ["oaa", "bat", "eco"]; MODES = ["r2", "fb", "r6", "r8"]; VAR = ["", "_drop"]
SHIFTS = [0, 64, -64, 128, -128, 192, -192, 256]
hz = lambda p: p[p.shape[0]//2-8:p.shape[0]//2+8].mean(0)
rr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
def near(a, b, k, tol=8, axis=-1): return max(rr(a, np.roll(b, k + d, axis=axis)) for d in range(-tol, tol + 1))
def load(sc, ds, mk, md, v):
    fp = f"{R}/{sc}/pred_{ds}_{mk}_{md}{v}.npy"; return np.load(fp) if os.path.exists(fp) else None
rows = []
for ds, mk, md, v in itertools.product(DS, MODELS, MODES, VAR):
    P = {sc: (load(sc, ds, mk, md, v), load(sc + "_45rotated", ds, mk, md, v)) for sc in scenes}
    P = {k: p for k, p in P.items() if p[0] is not None and p[1] is not None}
    if not P: continue
    allh = [hz(x) for p in P.values() for x in p]; prior = np.mean(allh, 0)
    for sc, (a, b) in P.items():
        ha, hb = hz(a), hz(b); r = {k: near(ha, hb, k) for k in SHIFTS}
        sign = 1 if r[64] >= r[-64] else -1; r_rot = r[sign * 64]; r_null = max(x for k, x in r.items() if abs(k) != 64)
        rf = {k: near(a, b, k, tol=8, axis=1) for k in SHIFTS}; rf_rot = max(rf[64], rf[-64]); rf_null = max(x for k, x in rf.items() if abs(k) != 64)
        others = [o for o in P if o != sc and o.split("_", 1)[1] == sc.split("_", 1)[1]]       # same room, other position
        xs = [max(near(ha, hz(P[o][1]), 64), near(ha, hz(P[o][1]), -64)) for o in others]
        n = len(allh); pri = (prior * n - ha) / (n - 1)                                     # leave-one-out prior
        rows.append(dict(ds=ds, model=mk, mode=md, var=v or "none", scene=sc, r0=r[0], r_rot=r_rot, sign=sign, r_null=r_null, E=r_rot - r_null,
                         Efull=rf_rot - rf_null, r_prior=rr(ha, pri), r_xscene=float(np.mean(xs)) if xs else float("nan")))
json.dump(rows, open(f"{OUT}/rows.json", "w"), indent=1)
L = ["ds\tmodel\tmode\tvar\tr0\tr_rot\tr_null\tE\tEfull\tr_prior\tr_xscene\tsign+/-\tgo_pairs"]
summ = {}
for ds, mk, md, v in itertools.product(DS, MODELS, MODES, VAR):
    rs = [x for x in rows if (x["ds"], x["model"], x["mode"], x["var"]) == (ds, mk, md, v or "none")]
    if not rs: continue
    m = lambda k: float(np.nanmean([x[k] for x in rs])); sg = collections.Counter(x["sign"] for x in rs)
    go = sum(1 for x in rs if x["r_rot"] >= 0.6 and x["E"] >= 0.2); summ[(ds, mk, md, v or "none")] = (m("E"), m("Efull"), m("r_prior"))
    L.append(f"{ds}\t{mk}\t{md}\t{v or 'none'}\t{m('r0'):.2f}\t{m('r_rot'):.2f}\t{m('r_null'):.2f}\t{m('E'):+.2f}\t{m('Efull'):+.2f}\t{m('r_prior'):.2f}\t{m('r_xscene'):.2f}\t{sg[1]}/{sg[-1]}\t{go}/{len(rs)}")
open(f"{OUT}/summary.tsv", "w").write("\n".join(L) + "\n"); print("\n".join(L))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (idx, title) in zip(axes, [(0, "E = r(correct 45° roll) − r(best wrong roll), horizon"), (1, "E, full map"), (2, "r(prediction, leave-one-out mean of all captures)")]):
    for j, (ds, mk) in enumerate(itertools.product(DS, MODELS)):
        ys = [summ.get((ds, mk, md, "none"), (np.nan,)*3)[idx] for md in MODES]
        if np.all(np.isnan(ys)): continue
        ax.plot([2, 4, 6, 8], ys, "-o", label=f"{mk}/{ds}")
    ax.axhline(0 if idx < 2 else 0.7, color="0.5", ls="--", lw=1); ax.set_xticks([2, 4, 6, 8]); ax.set_xlabel("channels"); ax.set_title(title, fontsize=9); ax.grid(alpha=.3)
axes[0].set_ylabel("score"); axes[0].legend(fontsize=7, ncol=2)
fig.suptitle("Rotation-equivariance oracle on 6 paired real captures (scene vs scene_45rotated), no GT", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_rot_equiv.png", dpi=120); print("saved", f"{OUT}/fig_rot_equiv.png")
