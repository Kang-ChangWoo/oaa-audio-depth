#!/usr/bin/env python3
"""Training-free physics baseline on the real binaural captures: first-reflection time per ear direction.

For every ear clip (48 kHz, 1 s, direct arrival near the start): align the direct arrival, take the smoothed
Hilbert envelope (0.3 ms), and pick the first prominent peak after the direct window (>1.2 ms after the direct,
above `thr_db` relative to the direct peak).  Distance d = c * t / 2 (co-located source assumption; only the
*shape* of the profile matters for the oracles).  Also reports the tail/direct energy ratio per direction.
Directions: ear azimuth = heading + 90 (left) / heading + 270 (right).  The 16-direction profile is expanded
to a 512-column horizon by nearest neighbour so rot_equiv-style roll tests apply unchanged.

  python3 experiments/physics_baseline_20261203/first_echo_baseline.py --capture cw_realdata/data_main5/hear360_v4_1104 --out <dir>
Writes <out>/<scene>/profile_<ring>_<feature>_<thr>.npy (512,) for ring in {ring0, ring45} (base capture) and the
rotated capture's ring0, plus a summary of test-retest / equivariance / negative controls.
"""
import os, sys, json, glob, argparse
import numpy as np, soundfile as sf
from scipy.signal import hilbert, butter, sosfiltfilt
ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--out", required=True); ap.add_argument("--mono-subdir", default="mono_audio")
A = ap.parse_args(); FS = 48000; C = 343.0
def find_direct(x):
    a = np.abs(x); on = int(np.argmax(a > 0.5 * a.max())); return on + int(np.argmax(a[on:on + 48]))
def envelope(x):
    e = np.abs(hilbert(x)); k = int(0.0003 * FS); return np.convolve(e, np.ones(k) / k, mode="same")
def first_echo_m(x, thr_db):
    pk = find_direct(x); e = envelope(x); e = e / (e[pk] + 1e-12)
    t0 = pk + int(0.0012 * FS); t1 = pk + int(0.06 * FS)                     # 1.2 ms .. 60 ms after the direct (10 m round trip)
    seg = e[t0:t1]; thr = 10 ** (thr_db / 20)
    # first local maximum above threshold
    for i in range(1, len(seg) - 1):
        if seg[i] >= thr and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]:
            return C * ((t0 + i - pk) / FS) / 2
    return C * ((t1 - pk) / FS) / 2                                           # nothing above threshold -> far
def tail_direct(x):
    pk = find_direct(x); d1 = pk + 48; return float((x[d1:d1 + 2700] ** 2).sum() / ((x[max(0, pk - 24):d1] ** 2).sum() + 1e-12))
def load_scene(scene_dir):
    md = json.load(open(os.path.join(scene_dir, A.mono_subdir, "manifest.json"))); out = {}
    for e in md:
        y, sr = sf.read(os.path.join(scene_dir, A.mono_subdir, e["file"]), dtype="float32"); y = y[:, 0] if y.ndim > 1 else y
        assert sr == FS; out[(e["heading_deg"], e["ear"])] = y
    return out
def profile(clips, headings, feat, thr):
    """(16 or 8 directions) -> (512,) nearest-neighbour horizon, direction = ear azimuth."""
    vals = {}
    for h in headings:
        for ear, off in (("left", 90), ("right", 270)):
            x = clips.get((h, ear));
            if x is None: continue
            vals[(h + off) % 360] = first_echo_m(x, thr) if feat == "echo" else np.log(tail_direct(x) + 1e-6)
    az = np.array(sorted(vals)); v = np.array([vals[a] for a in az]); cols = np.arange(512) / 512 * 360
    d = np.abs((cols[:, None] - az[None, :] + 180) % 360 - 180); return v[d.argmin(1)]
rr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
def near(a, b, k, tol=8): return max(rr(a, np.roll(b, k + d)) for d in range(-tol, tol + 1))
scenes = sorted(os.path.basename(d) for d in glob.glob(os.path.join(A.capture, "*")) if os.path.isdir(d) and not d.endswith("rotated") and os.path.exists(os.path.join(d, A.mono_subdir, "manifest.json")))
SH = [0, 64, -64, 128, -128, 192, -192, 256]; res = []
for feat in ("echo", "tdr"):
    for thr in ((-12, -18) if feat == "echo" else (0,)):
        P = {}
        for sc in scenes:
            base = load_scene(os.path.join(A.capture, sc)); rot = load_scene(os.path.join(A.capture, sc + "_45rotated"))
            P[sc] = dict(ring0=profile(base, [0, 90, 180, 270], feat, thr), ring45=profile(base, [45, 135, 225, 315], feat, thr), rot=profile(rot, [0, 90, 180, 270], feat, thr))
            os.makedirs(f"{A.out}/{sc}", exist_ok=True)
            for k, v in P[sc].items(): np.save(f"{A.out}/{sc}/profile_{k}_{feat}_{thr}.npy", v)
        R0, RE, RR_, RN, XS = [], [], [], [], []
        for sc in scenes:
            a45, a0, b = P[sc]["ring45"], P[sc]["ring0"], P[sc]["rot"]
            r = {k: near(a45, b, k) for k in SH}; R0.append(r[0]); RE.append(r[0] - max(v for k, v in r.items() if k != 0))
            q = {k: near(a0, b, k) for k in SH}; rrot = max(q[64], q[-64]); RR_.append(rrot); RN.append(max(v for k, v in q.items() if abs(k) != 64))
            others = [o for o in scenes if o != sc and o.split("_", 1)[1] == sc.split("_", 1)[1]]
            XS += [max(near(a0, P[o]["rot"], 64), near(a0, P[o]["rot"], -64)) for o in others]
        row = dict(feature=feat, thr_db=thr, retest_r0=float(np.mean(R0)), retest_E=float(np.mean(RE)), r_rot=float(np.mean(RR_)), r_null=float(np.mean(RN)), E=float(np.mean(RR_)) - float(np.mean(RN)), r_xscene=float(np.mean(XS)), per_scene_r0=[round(v, 2) for v in R0], n=len(scenes))
        res.append(row); print(f"{feat:5s} thr={thr:4}: retest r0={row['retest_r0']:+.2f} (E_retest {row['retest_E']:+.2f}) | equivariance r_rot={row['r_rot']:+.2f} r_null={row['r_null']:+.2f} E={row['E']:+.2f} | neg-ctrl x-scene {row['r_xscene']:+.2f} | per-scene r0 {row['per_scene_r0']}")
json.dump(res, open(f"{A.out}/summary.json", "w"), indent=1)
