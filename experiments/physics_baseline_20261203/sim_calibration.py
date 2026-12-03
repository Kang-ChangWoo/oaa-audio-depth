#!/usr/bin/env python3
"""Calibrate training-free per-direction features against ground truth in simulation (cycle 10).

For Replica off3 test IRs (every 10th, r8 = 4 yaws x 2 ears): per channel, first-reflection distance (envelope
peak after 1.2 ms at -12/-16/-20 dB) and simple tail features (log tail/direct, energy centroid, band-energy
ratios, 50 %-energy distance) vs the GT horizon depth at the ear's azimuth (+-8 deg, middle 16 rows). The ERP
azimuth convention is fitted on 60 train samples (sign x 90-degree offset) and reported on test; a shuffled
pairing gives the null.  DATA_MODULE=data_0422 python3 experiments/physics_baseline_20261203/sim_calibration.py"""
import sys, os, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, REPO); os.chdir(REPO)
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.setdefault("R0422_SPLIT", "off3")
import data_0422 as D
from scipy.signal import hilbert
FS = 48000; C = 343.0; MD = D.MAX_DEPTH; CH = D._CH["r8"]
def find_direct(x):
    a = np.abs(x); on = int(np.argmax(a > 0.5 * a.max())); return on + int(np.argmax(a[on:on + 48]))
def env(x):
    pk = find_direct(x); e = np.abs(hilbert(x)); k = int(0.0003 * FS); e = np.convolve(e, np.ones(k) / k, "same"); return pk, e / (e[pk] + 1e-12)
def first_echo(x, thr_db, start_ms=1.2):
    pk, e = env(x); t0 = pk + int(start_ms / 1000 * FS); t1 = pk + int(0.06 * FS); seg = e[t0:t1]; thr = 10 ** (thr_db / 20)
    for i in range(1, len(seg) - 1):
        if seg[i] >= thr and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]: return C * ((t0 + i - pk) / FS) / 2
    return np.nan
def feats(x):
    pk, e = env(x); d1 = pk + 48; tail = x[d1:d1 + 2700]; direct = x[max(0, pk - 24):d1]
    f = {"echo-12dB": first_echo(x, -12), "echo-16dB": first_echo(x, -16), "echo-20dB": first_echo(x, -20),
         "log_tail_direct": np.log((tail ** 2).sum() / ((direct ** 2).sum() + 1e-12) + 1e-9)}
    t = np.arange(len(e) - pk) / FS; w = e[pk:] ** 2; dist = C * t / 2; f["centroid_m"] = (dist * w).sum() / (w.sum() + 1e-12)
    b = lambda lo, hi: (w[(dist >= lo) & (dist < hi)]).sum() + 1e-12
    f["log_e13_e36"] = np.log(b(1, 3) / b(3, 6)); cw = np.cumsum(w[48:]); f["d50_m"] = dist[48 + int(np.searchsorted(cw, 0.5 * cw[-1]))]
    return f
def sample(split_idx, idx):
    sc, st = split_idx[idx]; g, m = D._load_depth(f"{D.ROOT}/{sc}/erp_depth/erp_depth_{st:03d}.npy"); g = (g * MD)[0].numpy(); m = m[0].numpy() > 0
    hz = np.nanmedian(np.where(m[120:136], g[120:136], np.nan), 0); return hz, D._load_wave(sc, st, "r8").numpy()
def gt_at(hz, az, sign, off):
    col = int(round(((sign * az + off) % 360) / 360 * 512)); v = hz[[(col + d) % 512 for d in range(-11, 12)]]; v = v[np.isfinite(v)]; return float(np.median(v)) if len(v) >= 6 else np.nan
tr = D._index("train"); te = D._index("test"); rng = np.random.default_rng(0); tr_idx = rng.choice(len(tr), 60, replace=False); te_idx = list(range(0, len(te), 10))
def collect(split, idxs):
    rows = []
    for i in idxs:
        hz, wav = sample(split, i)
        for c, (slot, ear) in enumerate(CH): rows.append(((90 * slot + (90 if ear == 0 else 270)) % 360, feats(wav[c]), hz))
    return rows
R = collect(tr, tr_idx); T = collect(te, te_idx)
print(f"{'feature':16s} {'frame':>10s} {'train r':>8s} {'TEST r':>7s} {'MAE m':>6s} {'|r| null95':>10s}")
for k in R[0][1]:
    best = None
    for sign in (1, -1):
        for off in (0, 90, 180, 270):
            x = np.array([r[1][k] for r in R]); y = np.array([gt_at(r[2], r[0], sign, off) for r in R]); m = np.isfinite(x) & np.isfinite(y); rr = np.corrcoef(x[m], y[m])[0, 1]
            if best is None or abs(rr) > abs(best[0]): best = (rr, sign, off)
    x = np.array([r[1][k] for r in T]); y = np.array([gt_at(r[2], r[0], best[1], best[2]) for r in T]); m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    null = [abs(np.corrcoef(x, rng.permutation(y))[0, 1]) for _ in range(200)]
    mae = np.mean(np.abs(x - y)) if k.startswith("echo") or k.endswith("_m") else float("nan")
    print(f"{k:16s} {str((best[1], best[2])):>10s} {best[0]:8.2f} {np.corrcoef(x, y)[0, 1]:7.2f} {mae:6.2f} {np.percentile(null, 95):10.2f}")
