#!/usr/bin/env python3
"""Reverberation of the real rooms vs the simulated training rooms (cycle 13).

RT60 uses a noise-corrected Schroeder curve over the first 1 s. Noise power is estimated from its final 50 ms.
The nominal -5..-25 dB fit stops when the remaining energy is less than 10 dB above the expected integrated noise.
A valid fit has a negative slope, at least 50 samples and 10 dB of span, and R² >= 0.90. Late levels use a
1 ms-smoothed envelope, dB re direct peak. Real: per-ear capture clips; sim: Replica training IRs ($REPLICA_ROOT).
  DATA_MODULE=data_0422 python3 experiments/reverb_gap_20261204/rt60_compare.py --capture cw_realdata/data_main5/hear360_v4_1104"""
import sys, os, json, glob, argparse, numpy as np, soundfile as sf
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, REPO); os.chdir(REPO)
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.setdefault("R0422_SPLIT", "off3")
import data_0422 as D
from scipy.signal import hilbert
ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--n-sim", type=int, default=60); A = ap.parse_args(); FS = 48000
def find_direct(x):
    a = np.abs(x); on = int(np.argmax(a > 0.5 * a.max())); return on + int(np.argmax(a[on:on + 48]))


def decay_fit(clip, pk):
    noise_len = int(0.050 * FS)
    noise_power = np.mean(clip[-noise_len:] ** 2)
    direct_power = clip[pk] ** 2
    late_noise = 10 * np.log10((noise_power + 1e-24) / (direct_power + 1e-24))
    energy = clip[pk:] ** 2
    integrated = np.cumsum(energy[::-1])[::-1]
    expected_noise = noise_power * np.arange(len(energy), 0, -1)
    below_noise_margin = np.flatnonzero(integrated <= 10 * expected_noise)
    stop = len(energy) - noise_len
    if below_noise_margin.size:
        stop = min(stop, int(below_noise_margin[0]))

    corrected = np.maximum(integrated - expected_noise, 1e-24)
    sch = 10 * np.log10(corrected / corrected[0])
    idx = np.flatnonzero((sch[:max(stop, 0)] <= -5) & (sch[:max(stop, 0)] >= -25))
    fit = dict(rt60=np.nan, fit_r2=np.nan, fit_valid=False, late_noise=late_noise,
               fit_start_db=np.nan, fit_end_db=np.nan, fit_start_ms=np.nan, fit_end_ms=np.nan)
    if not idx.size:
        return fit
    t = idx / FS
    levels = sch[idx]
    fit.update(fit_start_db=levels[0], fit_end_db=levels[-1], fit_start_ms=1e3 * t[0], fit_end_ms=1e3 * t[-1])
    if len(idx) < 50 or levels[0] - levels[-1] < 10:
        return fit

    slope, offset = np.polyfit(t, levels, 1)
    fit_r2 = 1 - np.var(levels - (slope * t + offset)) / np.var(levels)
    fit["fit_r2"] = fit_r2
    if slope < 0 and fit_r2 >= 0.90:
        fit.update(rt60=-60 / slope, fit_valid=True)
    return fit


def analyse(x, T=0.5):
    clip = x[:FS].astype(np.float64)
    pk = find_direct(clip); seg = clip[pk:pk + int(T * FS)]
    env = np.abs(hilbert(seg)); k = int(0.001 * FS); env = np.convolve(env, np.ones(k) / k, "same"); env = 20 * np.log10(env / (np.abs(x[pk]) + 1e-12) + 1e-9)
    lvl = lambda ms: float(np.median(env[int(ms / 1000 * FS) - 24:int(ms / 1000 * FS) + 24]))
    pre = 20 * np.log10(np.sqrt((x[:pk - 100] ** 2).mean()) / (np.abs(x[pk]) + 1e-12) + 1e-12) if pk > 300 else np.nan
    return dict(**decay_fit(clip, pk), L10=lvl(10), L60=lvl(58), L150=lvl(150), L300=lvl(300), L450=lvl(450), pre_noise=pre)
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
control = np.random.default_rng(0).normal(0, 0.03, FS)
control[49] = 1
control_result = analyse(control)
assert not control_result["fit_valid"] and np.isnan(control_result["fit_start_db"])
print(f"Stationary noise + impulse: noise={control_result['late_noise']:.2f} dB, fit=none, RT60=n/a, valid={control_result['fit_valid']}")


def fit_range(rows, start, end, unit):
    usable = [(row[start], row[end]) for row in rows if np.isfinite(row[start])]
    if not usable:
        return "n/a"
    lo, hi = np.median(usable, axis=0)
    return f"{lo:.2f} to {hi:.2f} {unit}"


print("Group             | Valid | RT60 s, median [p10,p90] | Candidate range dB | Candidate range ms | Fit R² | Last 50 ms noise dB")
for group, rows in groups:
    valid = [row for row in rows if row["fit_valid"]]
    print(f"{group:17s} | {len(valid):2d}/{len(rows):<2d} | {med(valid, 'rt60')} | "
          f"{fit_range(rows, 'fit_start_db', 'fit_end_db', 'dB')} | "
          f"{fit_range(rows, 'fit_start_ms', 'fit_end_ms', 'ms')} | {med(valid, 'fit_r2')} | {med(rows, 'late_noise')}")
for k in ("L10", "L60", "L150", "L300", "L450", "pre_noise"):
    print(f"{k:9s} " + "  |  ".join(f"{g}: {med(L, k)}" for g, L in groups))
print("Envelope levels and noise RMS in dB re direct peak. Candidate ranges are median endpoints over clips with usable samples.")
