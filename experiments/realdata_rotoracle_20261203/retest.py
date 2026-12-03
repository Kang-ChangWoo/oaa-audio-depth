#!/usr/bin/env python3
"""Test-retest reliability on physically identical real configurations (companion to rot_equiv.py).

The base capture's 45/135/225/315 heading ring (infer_realdata_main.py --rot 45) is the same physical
configuration as the <scene>_45rotated capture's 0/90/180/270 ring, recorded in a separate session.
A model whose output depends on the scene (or even just deterministically on the input) must agree at
roll 0; agreement at +-128 instead would mean the mount was turned the other way.

1) produce the retest predictions (CPU is fine, one forward per scene and checkpoint):
   for sc in 001_stroom ...; do DATA_MODULE=data_0422 python3 cw_realdata/infer_realdata_main.py --scene $sc \
       --run comparison/oaa_r8_fin --data-module data_0422 --rot 45 --out-dir <retest_dir>/$sc --tag _replica_oaa_r8_rot45; done
2) python3 experiments/realdata_rotoracle_20261203/retest.py --retest <retest_dir> --results cw_realdata/results_main5
"""
import os, argparse, json, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--retest", required=True); ap.add_argument("--results", default="cw_realdata/results_main5")
A = ap.parse_args(); SH = [0, 64, -64, 128, -128, 192, -192, 256]
hz = lambda p: p[p.shape[0]//2-8:p.shape[0]//2+8].mean(0); rr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
def near(a, b, k, tol=8): return max(rr(a, np.roll(b, k + d)) for d in range(-tol, tol + 1))
scenes = sorted(d for d in os.listdir(A.retest) if os.path.isdir(os.path.join(A.retest, d)))
rows = []
for tag in sorted({f.split("pred_")[1].rsplit("_r8_rot45", 1)[0] for sc in scenes for f in os.listdir(os.path.join(A.retest, sc)) if f.endswith("_rot45.npy")}):
    M = []
    for sc in scenes:
        fa = f"{A.retest}/{sc}/pred_{tag}_r8_rot45.npy"; fb = f"{A.results}/{sc}_45rotated/pred_{tag}_r8.npy"
        if not (os.path.exists(fa) and os.path.exists(fb)): continue
        a, b = hz(np.load(fa)), hz(np.load(fb)); r = [near(a, b, k) for k in SH]; M.append(r)
        rows.append(dict(tag=tag, scene=sc, **{f"r{k:+d}": v for k, v in zip(SH, r)}))
    M = np.array(M); print(f"{tag:12s} n={len(M)}  mean r by roll: " + "  ".join(f"{k:+4d}:{v:+.2f}" for k, v in zip(SH, M.mean(0))) + f"   argmax/scene: {[SH[i] for i in M.argmax(1)]}")
json.dump(rows, open(os.path.join(A.retest, "retest_rows.json"), "w"), indent=1)
