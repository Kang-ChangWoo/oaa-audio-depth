#!/usr/bin/env python3
"""Does removing interaural level cues at inference make real-data predictions more stable or more
scene-like?  Compares, with and without --ear-mean, (i) test-retest horizon r at roll 0 between the base
capture's 45-offset ring and the physically identical _45rotated capture, and (ii) the rotation-equivariance
score E (r at the correct 45-degree roll minus the best wrong roll) between the base 0-ring and the rotated
capture.  Baseline predictions: cw_realdata/results_main5 (+ a retest dir); ear-mean predictions: --earmean dir
laid out as <dir>/<scene>/pred_<tag>_r8[_rot45].npy and <dir>/<scene>_45rotated/pred_<tag>_r8.npy.
  python3 experiments/binaural_contract_20261203/earmean_effect.py --base cw_realdata/results_main5 --retest <retest_dir> --earmean <earmean_dir>"""
import os, argparse, json, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--base", default="cw_realdata/results_main5"); ap.add_argument("--retest", required=True); ap.add_argument("--earmean", required=True)
A = ap.parse_args(); SH = [0, 64, -64, 128, -128, 192, -192, 256]
hz = lambda p: p[p.shape[0]//2-8:p.shape[0]//2+8].mean(0); rr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
def near(a, b, k, tol=8): return max(rr(a, np.roll(b, k + d)) for d in range(-tol, tol + 1))
scenes = sorted(d for d in os.listdir(A.earmean) if os.path.isdir(os.path.join(A.earmean, d)) and not d.endswith("_45rotated"))
tags = ["replica_oaa", "mp3d_oaa", "replica_bat"]
def ld(p): return np.load(p) if os.path.exists(p) else None
print(f"{'tag':12s} {'variant':9s} | {'retest r0':>9s} {'retest E':>8s} | {'equiv r_rot':>11s} {'equiv r_null':>12s} {'E':>6s}  n")
out = []
for tag in tags:
    for variant in ("baseline", "earmean"):
        R0 = []; RE = []; RR = []; RN = []
        for sc in scenes:
            if variant == "baseline":
                a45 = ld(f"{A.retest}/{sc}/pred_{tag}_r8_rot45.npy"); b = ld(f"{A.base}/{sc}_45rotated/pred_{tag}_r8.npy"); a0 = ld(f"{A.base}/{sc}/pred_{tag}_r8.npy")
            else:
                a45 = ld(f"{A.earmean}/{sc}/pred_{tag}_r8_rot45.npy"); b = ld(f"{A.earmean}/{sc}_45rotated/pred_{tag}_r8.npy"); a0 = ld(f"{A.earmean}/{sc}/pred_{tag}_r8.npy")
            if a45 is None or b is None or a0 is None: continue
            h45, hb, h0 = hz(a45), hz(b), hz(a0)
            r = {k: near(h45, hb, k) for k in SH}; R0.append(r[0]); RE.append(r[0] - max(v for k, v in r.items() if k != 0))
            q = {k: near(h0, hb, k) for k in SH}; rrot = max(q[64], q[-64]); RR.append(rrot); RN.append(max(v for k, v in q.items() if abs(k) != 64))
            out.append(dict(tag=tag, variant=variant, scene=sc, retest_r0=r[0], retest_E=RE[-1], r_rot=rrot, r_null=RN[-1], E=rrot - RN[-1]))
        if R0: print(f"{tag:12s} {variant:9s} | {np.mean(R0):9.2f} {np.mean(RE):8.2f} | {np.mean(RR):11.2f} {np.mean(RN):12.2f} {np.mean(RR)-np.mean(RN):6.2f}  {len(R0)}")
json.dump(out, open(os.path.join(A.earmean, "earmean_effect_rows.json"), "w"), indent=1)
