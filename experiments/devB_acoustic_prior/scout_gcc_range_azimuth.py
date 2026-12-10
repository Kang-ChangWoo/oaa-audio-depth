#!/usr/bin/env python3
"""Scout CPU check (NEXT_CONTRIBUTION_SCOUT candidate C2): does a physics-derived, world-frame
range x azimuth echo map built from the 4 binaural headings carry finer direction than the
hemisphere-scale ILD cue?

Rig fact (verified on room_2 steps 0-3): the emitter is fixed in the world while the head rotates;
the direct-path ITD is 0 / -7 / 0 / +7 samples at yaw 0/90/180/270. For a reflection from world
azimuth theta, heading k sees lateral angle theta - psi_k, so the GCC-PHAT lag of heading k gives
s_k ~ sin(theta - psi_k); headings 0 and 2 give +/- sin(theta), headings 1 and 3 give -/+ cos(theta)
(up to the yaw sign sigma) -> theta = atan2(s0 - s2, sigma (s3 - s1)), no front/back ambiguity.

Per sample (front = slot 0 of its 4-yaw group, so the depth map frame is heading 0):
  map  M[r, a]: for sliding windows of WIN samples (hop HOPW) after the direct path, GCC-PHAT per
                heading (x UP upsampled), lateral s_k = lag_k / tau_max, theta = atan2(...),
                weight = mean GCC peak height; accumulated into range bins (round trip, 279.9
                samples per metre) x azimuth bins with a von Mises kernel.
  GT   G[r, a]: cos-latitude-weighted ERP pixels binned by (depth, azimuth).
Score: per range bin with GT mass, Pearson r of the azimuth profiles of M and G, GT-mass weighted;
       plus the circular error of the azimuth peak per range bin.
Controls: (i) shuffled GT (another sample), (ii) ILD-only order-1 direction (energy, no time
          difference), (iii) wrong yaw sign / heading-permuted.
Calibration (yaw sign sigma, map azimuth offset/flip) is chosen on TRAIN scenes and frozen
before scoring VAL scenes.

  DATA_MODULE=data_0422 python experiments/devB_acoustic_prior/scout_gcc_range_azimuth.py --n-cal 160 --n-eval 400 --out results/scout_gcc.json
"""
import os, sys, json, argparse, math
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
import soundfile as sf
import data_0422 as D

ap = argparse.ArgumentParser()
ap.add_argument("--n-cal", type=int, default=160); ap.add_argument("--n-eval", type=int, default=400)
ap.add_argument("--win", type=int, default=96); ap.add_argument("--hopw", type=int, default=24)
ap.add_argument("--up", type=int, default=8); ap.add_argument("--naz", type=int, default=32)
ap.add_argument("--rmax", type=float, default=5.0); ap.add_argument("--dr", type=float, default=0.25)
ap.add_argument("--lat-band", type=float, default=90.0, help="GT uses only pixels with |elevation| < this (deg)")
ap.add_argument("--depth-as-range", action="store_true", help="legacy (wrong): treat the stored ERP value as range along the ray; default converts cubemap z-depth to range")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="")
A = ap.parse_args()
rng = np.random.RandomState(A.seed)
SPM = 279.9                                   # samples per metre of range (round trip, 48 kHz)
T0, T1 = 60, int(A.rmax * SPM)               # skip the direct path (spike at 49)
RB = np.arange(0.0, A.rmax + 1e-6, A.dr); NR = len(RB) - 1
AZC = (np.arange(A.naz) + 0.5) * 2 * np.pi / A.naz
HANN = np.hanning(A.win)


def group_wavs(scene, base):
    return [sf.read(f"{D.ROOT}/{scene}/audio_wav/audio_{base + k:03d}.wav", dtype="float32")[0].T for k in range(4)]


def gcc_lag(x, y, maxlag):
    n = 1 << int(math.ceil(math.log2(2 * len(x)))); N = n * A.up
    X = np.fft.rfft(x, n); Y = np.fft.rfft(y, n); Cxy = X * np.conj(Y); Cxy /= np.abs(Cxy) + 1e-12
    c = np.fft.irfft(Cxy, N); c = np.concatenate([c[-maxlag * A.up:], c[:maxlag * A.up + 1]])
    i = int(c.argmax()); return (i - maxlag * A.up) / A.up, float(c[i])


def tau_max_from_direct(w):
    lags = [gcc_lag(w[k][0][30:120], w[k][1][30:120], 20)[0] for k in (1, 3)]
    return max(1.0, 0.5 * (abs(lags[0]) + abs(lags[1])))


def windows():
    return range(T0, T1 - A.win, A.hopw)


def lateral_series(w, tmax):
    out = []                                  # per window: s_k (4,), weight, centre sample
    for t in windows():
        s = np.zeros(4); g = np.zeros(4)
        for k in range(4):
            lag, pk = gcc_lag(w[k][0][t:t + A.win] * HANN, w[k][1][t:t + A.win] * HANN, int(tmax) + 3)
            s[k] = np.clip(-lag / tmax, -1, 1); g[k] = pk
        out.append((s, g.mean(), t + A.win // 2))
    return out


def ild_series(w):
    out = []
    for t in windows():
        e = np.array([[np.sum((w[k][ear][t:t + A.win] * HANN) ** 2) + 1e-12 for ear in (0, 1)] for k in range(4)])
        s = np.clip((10 * np.log10(e[:, 0] / e[:, 1])) / 20.0, -1, 1)      # left-positive lateralisation proxy
        out.append((s, float(e.sum()), t + A.win // 2))
    return out


def build_map(series, sigma, kappa=6.0):
    M = np.zeros((NR, A.naz))
    for s, wt, tc in series:
        r = tc / SPM; ri = np.searchsorted(RB, r) - 1
        if ri < 0 or ri >= NR: continue
        th = math.atan2(s[0] - s[2], sigma * (s[3] - s[1]))
        M[ri] += wt * np.exp(kappa * (np.cos(AZC - th) - 1))
    return M


def gt_map(scene, step, flip, off):
    dep = np.load(f"{D.ROOT}/{scene}/erp_depth/erp_depth_{step:03d}.npy")
    Hh, Ww = dep.shape
    lat = (0.5 - (np.arange(Hh) + 0.5) / Hh) * np.pi; wlat = np.cos(lat)[:, None] * np.ones((1, Ww))
    az = (np.arange(Ww) + 0.5) / Ww * 2 * np.pi; az = (flip * az + off) % (2 * np.pi)
    azi = np.minimum((az / (2 * np.pi) * A.naz).astype(int), A.naz - 1)[None, :].repeat(Hh, 0)
    if not A.depth_as_range:                  # stored value = cubemap z-depth (verified: floor flat in z, CV 0.002); range = z / max|unit dir component|
        LAT = lat[:, None] * np.ones((1, Ww)); AZ = np.ones((Hh, 1)) * ((np.arange(Ww) + 0.5) / Ww * 2 * np.pi)[None, :]
        vx, vy, vz = np.cos(LAT) * np.cos(AZ), np.cos(LAT) * np.sin(AZ), np.sin(LAT)
        dep = dep / np.maximum(np.maximum(np.abs(vx), np.abs(vy)), np.abs(vz))
    m = np.isfinite(dep) & (dep > 0) & (np.abs(np.degrees(lat))[:, None] < A.lat_band); ri = np.searchsorted(RB, dep) - 1; m &= (ri >= 0) & (ri < NR)
    G = np.zeros((NR, A.naz)); np.add.at(G, (ri[m], azi[m]), wlat[m]); return G


def score(M, G):
    rs, ws, errs = [], [], []
    for i in range(NR):
        g, m = G[i], M[i]
        if g.sum() < 1e-6 * G.sum() + 1e-9 or g.std() == 0 or m.std() == 0: continue
        rs.append(np.corrcoef(g, m)[0, 1]); ws.append(g.sum())
        d = abs(AZC[g.argmax()] - AZC[m.argmax()]); errs.append(min(d, 2 * np.pi - d))
    if not rs: return np.nan, np.nan
    return float(np.average(rs, weights=ws)), float(np.degrees(np.average(errs, weights=ws)))


def samples(split, n):
    groups = sorted({(sc, 4 * (st // 4)) for sc, st in D._index(split)})
    idx = rng.choice(len(groups), min(n, len(groups)), replace=False)
    return [groups[i] for i in idx]


def prepare(lst):
    data = []
    for sc, base in lst:
        w = group_wavs(sc, base); tm = tau_max_from_direct(w)
        data.append((sc, base, lateral_series(w, tm), ild_series(w), tm))
    return data


cal = prepare(samples("train", A.n_cal))
best = None
for sigma in (1, -1):
    for flip in (1, -1):
        for off in np.arange(0, 2 * np.pi, np.pi / 2):
            r = np.nanmean([score(build_map(x[2], sigma), gt_map(x[0], x[1], flip, off))[0] for x in cal])
            if best is None or r > best[0]: best = (r, sigma, flip, off)
_, SIG, FLIP, OFF = best
print(f"[cal] train n={len(cal)} best r={best[0]:.3f} sigma={SIG} flip={FLIP} off={np.degrees(OFF):.0f} deg", flush=True)

ev = prepare(samples("val", A.n_eval))
res = {"gcc": [], "gcc_wrong_sigma": [], "ild": [], "shuffled_gt": []}
perm = rng.permutation(len(ev))
for i, x in enumerate(ev):
    G = gt_map(x[0], x[1], FLIP, OFF); Gs = gt_map(ev[perm[i]][0], ev[perm[i]][1], FLIP, OFF)
    res["gcc"].append(score(build_map(x[2], SIG), G))
    res["gcc_wrong_sigma"].append(score(build_map(x[2], -SIG), G))
    res["ild"].append(score(build_map(x[3], SIG), G))
    res["shuffled_gt"].append(score(build_map(x[2], SIG), Gs))
summ = {}
for k, v in res.items():
    a = np.array(v, float); ok = np.isfinite(a[:, 0])
    bs = [np.nanmean(rng.choice(a[ok, 0], ok.sum())) for _ in range(2000)]
    summ[k] = {"n": int(ok.sum()), "mean_r": float(np.nanmean(a[:, 0])), "ci95_r": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
               "mean_peak_err_deg": float(np.nanmean(a[:, 1]))}
    print(f"{k:16s} n={summ[k]['n']:4d}  r={summ[k]['mean_r']:+.3f} [{summ[k]['ci95_r'][0]:+.3f},{summ[k]['ci95_r'][1]:+.3f}]  peak err {summ[k]['mean_peak_err_deg']:.1f} deg", flush=True)
out = {"args": vars(A), "calibration": {"r_train": best[0], "sigma": SIG, "flip": FLIP, "offset_deg": float(np.degrees(OFF))},
       "tau_max_samples_median": float(np.median([x[4] for x in ev])), "summary": summ}
if A.out:
    os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True); json.dump(out, open(A.out, "w"), indent=1); print("wrote", A.out)
