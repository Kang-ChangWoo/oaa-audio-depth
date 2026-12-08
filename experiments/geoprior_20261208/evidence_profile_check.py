"""Simulated side of the shared range-evidence question (CPU, no model).

For rendered Replica impulse responses: echo-energy range profile A_sim (Hilbert envelope^2 of the
first heading's two ears, direct arrival removed, binned into K delay-uniform range bins by
r = c t / 2) versus Phi(GT), the range histogram of the ground-truth panorama (solid-angle
weighted; "count" = pixel count, "r2" = additionally weighted by 1/r^2 falloff). Reported per
capture condition: clean, and with the capture defects of augcapture.py injected at fixed
strength (3 ms sweep excitation, -20 dB noise floor, +12 dB tail gain, all three).
Outputs W1(A_sim, Phi) in metres, the baseline W1(mean Phi, Phi), and A_sim's mass beyond 6 m.
  REPLICA_ROOT=<replica_0422 root> python experiments/geoprior_20261208/evidence_profile_check.py
"""
import os, sys, glob, json
import numpy as np, soundfile as sf
from scipy.signal import hilbert, fftconvolve, chirp

R = os.environ["REPLICA_ROOT"]; SR = 48000; C = 343.0; K = 16; N = 2799; DIRECT_END = 97
DIRECT = 49      # sample of the direct arrival = range origin (emitter and receiver are co-located)
SCENES = ["apartment_0", "frl_apartment_0", "office_0", "room_0"]          # train scenes only
edges = np.linspace(0.4 - 0.32, 10.0 + 0.32, K + 1); cen = (edges[1:] + edges[:-1]) / 2
rng = np.random.default_rng(0)


def sweep(ms):
    n = max(2, int(ms / 1000 * SR)); t = np.arange(n) / SR
    s = chirp(t, 500, t[-1], 20000, method="linear") * np.hanning(n) ** 0.5
    return s / (np.abs(s).max() + 1e-12)


def defect(y, sw_ms=0.0, floor_db=None, tail_db=0.0):
    y = y.copy(); y[DIRECT_END:] *= 10 ** (tail_db / 20); skip = 120; delay = 0.0
    if sw_ms > 0:
        s = sweep(sw_ms); y = np.stack([fftconvolve(c, s)[:N] for c in y.T], 1); skip += len(s)
        delay = float((np.arange(len(s)) * s ** 2).sum() / (s ** 2).sum())      # energy centroid of the excitation
    if floor_db is not None:
        nz = rng.standard_normal(y.shape) * 10 ** (floor_db / 20) * np.abs(y).max(); nz[:DIRECT_END] = 0; y = y + nz
    return y, skip, delay


def profile(y, skip, delay=0.0):
    """Range origin = the direct arrival (sample DIRECT), shifted by the excitation's delay when the
    response is convolved with a sweep. (Before 2026-12-08 the origin was sample 0 and the sweep
    delay was ignored: every profile sat 0.18 m too far, the sweep conditions a further ~0.26 m.)"""
    e = (np.abs(hilbert(y, axis=0)) ** 2).mean(1); e[:skip] = 0
    r = (np.arange(N) - DIRECT - delay) / SR * C / 2
    h, _ = np.histogram(r, edges, weights=e); return h / max(h.sum(), 1e-12)


def phi(d, mode):
    m = np.isfinite(d) & (d > 0); dd = np.clip(d, 0, 10)
    w = np.cos(np.linspace(np.pi / 2, -np.pi / 2, d.shape[0]))[:, None] * np.ones((1, d.shape[1]))
    if mode == "r2":
        w = w / np.maximum(dd, 0.3) ** 2
    h, _ = np.histogram(dd[m], edges, weights=w[m]); return h / max(h.sum(), 1e-12)


def w1(a, b):
    return float(np.abs(np.cumsum(a) - np.cumsum(b)).sum() * (cen[1] - cen[0]))


CONDS = {"clean": {}, "sweep3ms": {"sw_ms": 3.0}, "floor-20dB": {"floor_db": -20.0},
         "tail+12dB": {"tail_db": 12.0}, "all_three": {"sw_ms": 3.0, "floor_db": -20.0, "tail_db": 12.0}}
P = {m: [] for m in ("count", "r2")}; A = {c: [] for c in CONDS}
for sc in SCENES:
    n = len(glob.glob(f"{R}/{sc}/audio_wav/*.wav"))
    for i in range(0, min(n, 400), 5):
        y, _ = sf.read(f"{R}/{sc}/audio_wav/audio_{i:03d}.wav", frames=N, dtype="float64", always_2d=True)
        y = y[:, :2]; d = np.load(f"{R}/{sc}/erp_depth/erp_depth_{i:03d}.npy")
        for m in P: P[m].append(phi(d, m))
        for c, kw in CONDS.items():
            A[c].append(profile(*defect(y, **kw)))
out = {"n": len(P["count"]), "K": K, "bin_m": float(cen[1] - cen[0]), "W1_m": {}, "A_mass_beyond_6m": {}}
for m in P:
    Pm = np.array(P[m]); mean = Pm.mean(0)
    out["W1_m"][f"meanPhi_vs_Phi[{m}]"] = float(np.mean([w1(mean, p) for p in Pm]))
    for c in CONDS:
        out["W1_m"][f"A[{c}]_vs_Phi[{m}]"] = float(np.mean([w1(a, p) for a, p in zip(A[c], Pm)]))
    out[f"Phi[{m}]_mass_beyond_6m"] = float(Pm[:, cen > 6].sum(1).mean())
for c in CONDS:
    out["A_mass_beyond_6m"][c] = float(np.array(A[c])[:, cen > 6].sum(1).mean())
print(json.dumps(out, indent=1))
