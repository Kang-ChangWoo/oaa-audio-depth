#!/usr/bin/env python3
"""M0 (Developer B, DESIGN.md §7): are the label-free pretext targets geometric, and is masked-heading
modelling solvable by copying?  CPU only, Replica off3 TRAIN split, r8 groups (4 headings x 2 ears).

Per clip and channel, from the waveform alone:
  onset   first-reflection onset after the direct spike (sample 49): first sample of the smoothed energy
          envelope above `--rel-db` dB below the direct peak, converted to one-way range (343 m/s, 48 kHz)
  profile 18-bin log range-energy profile of the tail (one bin = one STFT hop = 160 samples = 0.57 m one-way)
  ild     broadband and 8-band interaural level difference (L - R, dB) per heading
Against the ERP depth (never used by the SSL itself): nearest surface in the heading's hemisphere, the
hemisphere's depth histogram over the same 18 range bins, and the left-right mean-depth asymmetry.
Both yaw sign conventions are evaluated and reported (the better one is marked, not assumed).

Shortcut check for T1: L1 between a hidden heading's token-grid log-spectrogram (64 x 128) and
(a) the pool mean, (b) the nearest visible heading (+-90 deg, same ear), (c) the mirror heading (180 deg).
  DATA_MODULE=data_0422 OMP_NUM_THREADS=8 python experiments/devB_acoustic_prior/checks/targets_check.py --n 200
"""
import os, sys, json, argparse, math
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); ap.add_argument("--rel-db", type=float, default=-30.0)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default=""); ap.add_argument("--skip", type=int, default=96)
ap.add_argument("--z-to-range", action="store_true", help="convert the stored cubemap z-depth to range along the ray (verified unit, 2026-12-10)")
A = ap.parse_args()
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.pop("REPLICA_SPEC_CACHE", None)
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
import data_0422 as D
from scipy.stats import spearmanr

SR, C_SOUND, DIRECT = 48000, 343.0, 49
HOP, NBIN = 160, 18
ds = D.WaveSet("train", "r8")
rng = np.random.RandomState(A.seed); idx = rng.choice(len(ds), A.n, replace=False)
poses = D.POSES["r8"]                                # [(yaw_rad, ear_sign)] x 8, channel order
yaws = [p[0] for p in poses]; ears = [p[1] for p in poses]

def envelope(w):                                      # (T,) -> smoothed energy, 1 ms box
    e = w.astype(np.float64) ** 2; k = 48
    return np.convolve(e, np.ones(k) / k, mode="same")
def onset_range(w):
    e = envelope(w); peak = e[DIRECT - 5: DIRECT + 6].max() + 1e-20
    start = DIRECT + A.skip                           # skip the direct spike and its skirt (96 samples = 0.34 m)
    thr = peak * 10 ** (A.rel_db / 10)
    above = np.nonzero(e[start:] > thr)[0]
    n = start + above[0] if len(above) else len(e) - 1
    return (n - DIRECT) * C_SOUND / SR / 2.0, n
def range_profile(w):                                 # 18 log-energy bins of the tail after the direct
    e = w.astype(np.float64) ** 2; start = DIRECT + 96
    bins = [e[start + b * HOP: start + (b + 1) * HOP].sum() for b in range(NBIN)]
    return np.log10(np.array(bins) + 1e-12)
def hemisphere(depth, mask, yaw, sign):
    """columns of the ERP facing `yaw` (+-90 deg); column c -> azimuth (c/W)*360-180 (deg), sign flips the yaw."""
    H, W = depth.shape; az = (np.arange(W) / W) * 360.0 - 180.0
    d = ((az - sign * math.degrees(yaw) + 180) % 360) - 180
    cols = np.abs(d) <= 90
    left = (d < 0) & cols; right = (d > 0) & cols
    m = (mask > 0)
    dep = depth * 10.0
    hem = dep[:, cols][m[:, cols]]
    nearest = hem.min() if hem.size else np.nan
    hist = np.histogram(hem, bins=NBIN, range=(0, NBIN * HOP * C_SOUND / SR / 2.0))[0].astype(float)
    hist = np.log10(hist / max(hist.sum(), 1) + 1e-4)
    lm = dep[:, left][m[:, left]].mean() if m[:, left].any() else np.nan
    rm = dep[:, right][m[:, right]].mean() if m[:, right].any() else np.nan
    return nearest, hist, lm - rm, dep[m].min()

rows = []; prof_rho = {1: [], -1: []}; copy = {"mean": [], "near90": [], "mirror180": []}
specs_all = []
for j, i in enumerate(idx):
    s = ds[int(i)]; w = s["wave"].numpy(); depth = s["depth"][0].numpy(); mask = s["mask"][0].numpy()
    if A.z_to_range:
        _H, _W = depth.shape; _lat = (0.5 - (np.arange(_H) + 0.5) / _H) * np.pi; _az = (np.arange(_W) + 0.5) / _W * 2 * np.pi
        _L = _lat[:, None]; _Z = _az[None, :]
        depth = depth / np.maximum(np.maximum(np.abs(np.cos(_L) * np.cos(_Z)), np.abs(np.cos(_L) * np.sin(_Z))), np.abs(np.sin(_L)) * np.ones_like(_Z))
    spec = D._stft_mag(torch.from_numpy(w)) if False else torch.stack([D._stft_mag(torch.from_numpy(w[k:k+1]))[0] for k in range(8)])  # (8,256,512)
    tok = torch.nn.functional.avg_pool2d(torch.log1p(spec).unsqueeze(1), 4).squeeze(1).numpy()   # (8,64,128)
    specs_all.append(tok)
    for h in range(4):
        L, R = 2 * h, 2 * h + 1
        r_on = [onset_range(w[L])[0], onset_range(w[R])[0]]
        prof = 0.5 * (range_profile(w[L]) + range_profile(w[R]))
        eL, eR = (w[L] ** 2).sum(), (w[R] ** 2).sum(); ild = 10 * np.log10((eL + 1e-12) / (eR + 1e-12))
        for sign in (1, -1):
            near, hist, asym, gmin = hemisphere(depth, mask, yaws[L], sign)
            rows.append(dict(i=int(i), h=h, sign=sign, onset=min(r_on), onset_mean=float(np.mean(r_on)), near=float(near), gmin=float(gmin), ild=float(ild), asym=float(asym)))
            if np.isfinite(hist).all(): prof_rho[sign].append(spearmanr(prof, hist).correlation)
    # T1 copy baselines: hidden heading h, same ear, predicted by copies
    for h in range(4):
        for e in range(2):
            tgt = tok[2 * h + e]
            copy["near90"].append(np.abs(tgt - tok[2 * ((h + 1) % 4) + e]).mean())
            copy["mirror180"].append(np.abs(tgt - tok[2 * ((h + 2) % 4) + e]).mean())
    if (j + 1) % 50 == 0: print(f"{j+1}/{A.n}", flush=True)
pool_mean = np.mean(np.stack(specs_all), axis=(0, 1))            # (64,128) mean over clips and channels
for tok in specs_all:
    for k in range(8): copy["mean"].append(np.abs(tok[k] - pool_mean).mean())
out = {"n_clips": A.n, "rel_db": A.rel_db, "seed": A.seed, "per_sign": {}}
for sign in (1, -1):
    R_ = [r for r in rows if r["sign"] == sign]
    g = lambda k: np.array([r[k] for r in R_])
    ok = np.isfinite(g("near")) & np.isfinite(g("asym"))
    out["per_sign"][str(sign)] = dict(
        spearman_onset_vs_hemisphere_nearest=float(spearmanr(g("onset")[ok], g("near")[ok]).correlation),
        spearman_onset_vs_global_nearest=float(spearmanr(g("onset")[ok], g("gmin")[ok]).correlation),
        spearman_ild_vs_lr_asymmetry=float(spearmanr(g("ild")[ok], g("asym")[ok]).correlation),
        mean_spearman_profile_vs_depth_hist=float(np.nanmean(prof_rho[sign])),
        n_headings=int(ok.sum()))
# null for ILD: shuffle pairing
R1 = [r for r in rows if r["sign"] == 1]; a = np.array([r["ild"] for r in R1]); b = np.array([r["asym"] for r in R1]); ok = np.isfinite(b)
null = [abs(spearmanr(rng.permutation(a[ok]), b[ok]).correlation) for _ in range(200)]
out["ild_null_95pct"] = float(np.percentile(null, 95))
out["onset_range_stats_m"] = dict(mean=float(np.mean([r["onset"] for r in R1])), p5=float(np.percentile([r["onset"] for r in R1], 5)), p95=float(np.percentile([r["onset"] for r in R1], 95)))
out["T1_copy_baselines_L1_log1p_tokengrid"] = {k: float(np.mean(v)) for k, v in copy.items()}
out["T1_target_std_log1p_tokengrid"] = float(np.std(np.stack(specs_all)))
best = max(out["per_sign"], key=lambda s: out["per_sign"][s]["spearman_onset_vs_hemisphere_nearest"]); out["better_yaw_sign"] = int(best)
path = A.out or f"experiments/devB_acoustic_prior/checks/targets_check_n{A.n}_s{A.seed}.json"
json.dump(out, open(path, "w"), indent=1); print(json.dumps(out, indent=1)); print("wrote", path)
