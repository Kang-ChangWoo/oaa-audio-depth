#!/usr/bin/env python3
"""Reverberation of the real rooms vs the simulated training rooms (cycle 13).

Schroeder backward integration over 0-500 ms after the direct arrival, RT60 from the -5..-25 dB slope, late levels
(1 ms-smoothed envelope, dB re direct peak) and the pre-direct noise floor. Real: per-ear clips of a capture
(mono_audio/manifest.json, 48 kHz, 1 s); sim: Replica training IRs ($REPLICA_ROOT, 1.7 s).
  DATA_MODULE=data_0422 python3 experiments/reverb_gap_20261204/rt60_compare.py --capture cw_realdata/data_main5/hear360_v4_1104"""
import sys, os, json, glob, argparse, numpy as np, soundfile as sf
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, REPO); os.chdir(REPO)
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.setdefault("R0422_SPLIT", "off3")
import data_0422 as D
from scipy.signal import hilbert
ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--n-sim", type=int, default=60); A = ap.parse_args(); FS = 48000
def find_direct(x):
    a = np.abs(x); on = int(np.argmax(a > 0.5 * a.max())); return on + int(np.argmax(a[on:on + 48]))
def analyse(x, T=0.5):
    pk = find_direct(x); seg = x[pk:pk + int(T * FS)].astype(np.float64); e = seg ** 2
    sch = np.cumsum(e[::-1])[::-1]; sch = 10 * np.log10(sch / sch[0] + 1e-12); t = np.arange(len(sch)) / FS; m = (sch <= -5) & (sch >= -25)
    rt60 = r2 = np.nan
    if m.sum() > 50:
        p = np.polyfit(t[m], sch[m], 1); rt60 = -60 / p[0] if p[0] < 0 else np.nan; r2 = 1 - np.var(sch[m] - np.polyval(p, t[m])) / np.var(sch[m])
    env = np.abs(hilbert(seg)); k = int(0.001 * FS); env = np.convolve(env, np.ones(k) / k, "same"); env = 20 * np.log10(env / (np.abs(x[pk]) + 1e-12) + 1e-9)
    lvl = lambda ms: float(np.median(env[int(ms / 1000 * FS) - 24:int(ms / 1000 * FS) + 24]))
    pre = 20 * np.log10(np.sqrt((x[:pk - 100] ** 2).mean()) / (np.abs(x[pk]) + 1e-12) + 1e-12) if pk > 300 else np.nan
    return dict(rt60=rt60, fit_r2=r2, L10=lvl(10), L60=lvl(58), L150=lvl(150), L300=lvl(300), L450=lvl(450), pre_noise=pre)
real = {}
for man in sorted(glob.glob(os.path.join(A.capture, "*", "mono_audio", "manifest.json"))):
    if "rotated" in man: continue
    room = man.split("/")[-3].split("_", 1)[1]
    for e in json.load(open(man)):
        y, _ = sf.read(os.path.join(os.path.dirname(man), e["file"]), dtype="float32"); real.setdefault(room, []).append(analyse(y[:, 0] if y.ndim > 1 else y))
tr = D._index("train"); rng = np.random.default_rng(0); sim = []
for i in rng.choice(len(tr), A.n_sim, replace=False):
    sc, st = tr[i]; y, _ = sf.read(f"{D.ROOT}/{sc}/audio_wav/audio_{st:03d}.wav", dtype="float32", always_2d=True); sim.append(analyse(y[:, 0]))
def med(L, k):
    v = np.array([r[k] for r in L], float); v = v[np.isfinite(v)]
    return f"{np.median(v):7.2f} [{np.percentile(v, 10):6.2f},{np.percentile(v, 90):6.2f}] n={len(v):3d}" if len(v) else "    n/a"
groups = [("SIM Replica train", sim)] + [(f"REAL {r}", L) for r, L in real.items()] + [("REAL all", sum(real.values(), []))]
for k in ("rt60", "fit_r2", "L10", "L60", "L150", "L300", "L450", "pre_noise"):
    print(f"{k:9s} " + "  |  ".join(f"{g}: {med(L, k)}" for g, L in groups))
print("rt60 in s; levels dB re direct peak (1 ms envelope); pre_noise = rms before the direct, dB re direct peak")
