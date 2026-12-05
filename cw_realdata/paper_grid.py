#!/usr/bin/env python3
"""results/paper/<scene>/grid.png: paper checkpoints (oaa_r8_fin / bat_r8_fin / eco_r8_fin|eco_r8) x preprocessing
{none, hp200, tdr} (+ optional _tta columns), vmax=6 m, plus Replica<->MP3D horizon agreement per column.
  python3 cw_realdata/paper_grid.py corner_new/3dio [--cols none,hp,tdr,hp_tta]"""
import numpy as np, os, sys, argparse
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--cols", default="none,hp,tdr")
ap.add_argument("--oaa-suffix", default="", help="e.g. 'circ': use pred_<ds>_oaa_<col>_circ.npy for the OAA rows (erp-circular decoder); grid saved as grid_<suffix>.png")
A = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results", "paper", A.scene)
COLS = A.cols.split(","); LBL = {"none": "raw", "hp": "hp200", "tdr": "tdr", "none_tta": "raw+rotTTA", "hp_tta": "hp200+rotTTA"}
ROWS = [("oaa", "replica", "OAA-CNN·Rep"), ("oaa", "mp3d", "OAA-CNN·MP3D"), ("bat", "replica", "BatVision·Rep"),
        ("bat", "mp3d", "BatVision·MP3D"), ("eco", "replica", "EchoDiff·Rep"), ("eco", "mp3d", "EchoDiff·MP3D")]
hz = lambda p: p[p.shape[0]//2-8:p.shape[0]//2+8].mean(0)
fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(4.4*len(COLS), 2.6*len(ROWS)), squeeze=False)
P = {}
for i, (mk, dk, rn) in enumerate(ROWS):
    for j, c in enumerate(COLS):
        sfx = f"_{A.oaa_suffix}" if (A.oaa_suffix and mk == "oaa") else ""
        ax = axes[i, j]; fp = os.path.join(R, f"pred_{dk}_{mk}_{c}{sfx}.npy"); ax.set_xticks([]); ax.set_yticks([])
        if not os.path.exists(fp): ax.set_title(f"{rn} · {LBL.get(c,c)} (missing)", fontsize=8); continue
        p = np.load(fp); P[(mk, dk, c)] = p
        ax.imshow(p, cmap="turbo", vmin=0, vmax=6, aspect="auto"); ax.set_title(f"{rn}{' [circ]' if sfx else ''} · {LBL.get(c,c)} (med {np.median(p):.2f}m)", fontsize=8)
fig.suptitle(f"scene: {A.scene} — paper ckpts (oaa_r8_fin / bat_r8_fin / eco_r8) x preprocessing, vmax=6m", fontsize=11)
gname = f"grid_{A.oaa_suffix}.png" if A.oaa_suffix else "grid.png"
fig.tight_layout(); fig.savefig(os.path.join(R, gname), dpi=100); print("saved", os.path.join(R, gname))
print(f"== {A.scene}: Replica<->MP3D horizon agreement r (same model, same preprocessing)")
for mk in ("oaa", "bat", "eco"):
    print(f"  {mk:4s}", "  ".join(f"{c}: {np.corrcoef(hz(P[(mk,'replica',c)]), hz(P[(mk,'mp3d',c)]))[0,1]:+.2f}" if (mk,'replica',c) in P and (mk,'mp3d',c) in P else f"{c}: n/a" for c in COLS))
print("== cross-model agreement with bat/replica (horizon r)")
for c in COLS:
    if ("bat", "replica", c) not in P: continue
    b = hz(P[("bat", "replica", c)])
    print(f"  {c:9s}", "  ".join(f"{mk}/{dk[:3]}: {np.corrcoef(b, hz(P[(mk,dk,c)]))[0,1]:+.2f}" for mk, dk, _ in ROWS if (mk, dk, c) in P and not (mk == 'bat' and dk == 'replica')))
