#!/usr/bin/env python3
"""Measurement-contract oracle: deconvolve each real ear clip by its own direct arrival.

The training input is an impulse response (band-limited spike at sample 49, then reflections). The real clips are
the raw response to a ~3 ms sweep, never deconvolved, with source / loudspeaker / microphone colouration included.
Without the source waveform, the direct arrival (first `win_ms` after onset) is the best available estimate of
source * speaker * mic, so a Wiener deconvolution by it removes source length and channel-common colouration at once.

  X_d(f) = X(f) conj(D(f)) / (|D(f)|^2 + lam * max|D|^2),  D = spectrum of the Hann-windowed direct segment.

Library: deconv_direct(x, fs, win_ms, lam, src=None) -> y (same length; direct becomes a spike at the onset).
CLI: write deconvolved copies of every <scene>/mono_audio clip to <scene>/mono_audio_deconv_w<win>_l<lam>/ (plus a
copied manifest.json, so cw_realdata/infer_realdata_main.py --mono-subdir ... runs unchanged) and print
direct-pulse width / band-level statistics before and after.  `--wrong-source` deconvolves each clip by a different
clip's direct segment (negative control).

  python3 experiments/deconv_oracle_20261203/deconv.py --capture cw_realdata/data_main5/hear360_v4_1104 --win-ms 3.5 --lam 1e-2
"""
import os, sys, json, glob, argparse, shutil
import numpy as np, soundfile as sf
from scipy.signal import hilbert
FS = 48000; C = 343.0
def find_direct(x):
    a = np.abs(x); on = int(np.argmax(a > 0.5 * a.max())); return on + int(np.argmax(a[on:on + 48]))
def direct_segment(x, win_ms, pre_ms=0.1, taper_ms=1.0):
    """Direct-arrival estimate of source*speaker*mic: full weight on the arrival, half-Hann taper at the end only
    (a symmetric Hann would weight the spike at the window start by ~0.06 and let the tail dominate)."""
    pk = find_direct(x); a = max(0, pk - int(pre_ms / 1000 * FS)); b = a + int((win_ms + pre_ms) / 1000 * FS)
    w = np.ones(b - a); nt = int(taper_ms / 1000 * FS); w[-nt:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, nt)))
    nr = max(1, int(pre_ms / 1000 * FS)); w[:nr] = np.linspace(0, 1, nr)
    d = x[a:b].astype(np.float64) * w; return d, pk
_REF = None
def ref_mag(n):
    """|D_sim|(f) on an n-point rfft grid: median direct-window magnitude of 400 Replica training IRs (zero phase)."""
    global _REF
    if _REF is None: z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_ref_direct_mag_48k.npz")); _REF = (z["f"], z["mag"])
    return np.interp(np.fft.rfftfreq(n, 1 / FS), _REF[0], _REF[1])
def deconv_direct(x, win_ms=3.5, lam=1e-2, src=None, srcmatch=False):
    """Wiener-deconvolve by the direct segment; with srcmatch=True re-shape to the simulated direct-pulse magnitude
    (zero phase), i.e. map real source*speaker*mic onto the training renderer's pulse instead of whitening."""
    d, pk = direct_segment(x, win_ms) if src is None else (src, find_direct(x))
    n = int(2 ** np.ceil(np.log2(len(x) + len(d)))); X = np.fft.rfft(x, n); Dd = np.fft.rfft(d, n)
    Y = X * np.conj(Dd) / (np.abs(Dd) ** 2 + lam * np.max(np.abs(Dd) ** 2))
    if srcmatch: Y = Y * ref_mag(n)
    y = np.fft.irfft(Y, n)
    # the filter is anchored at the start of the direct segment, so the spike lands at the segment's onset offset;
    # shift it back onto the original direct-arrival index
    shift = int(0.1 / 1000 * FS); y = np.roll(y, shift)[:len(x)]
    return (y / (np.abs(y).max() + 1e-12)).astype(np.float32)
def deconv_pair(xL, xR, win_ms=3.5, lam=1e-2, srcmatch=False, src=None):
    """Binaural pair with ONE shared source estimate (direct segment of L+R) and a common output scale, so the
    inter-ear level and spectral differences (ILD / HRTF) survive. Per-ear self-deconvolution would equalise the
    two ears' direct arrivals and destroy the interaural cue the models were trained on."""
    m = (xL.astype(np.float64) + xR.astype(np.float64)); d, pk = direct_segment(m, win_ms) if src is None else (src, find_direct(m))
    n = int(2 ** np.ceil(np.log2(len(m) + len(d)))); Dd = np.fft.rfft(d, n); g = ref_mag(n) if srcmatch else 1.0
    H = np.conj(Dd) / (np.abs(Dd) ** 2 + lam * np.max(np.abs(Dd) ** 2)) * g
    ys = [np.roll(np.fft.irfft(np.fft.rfft(x.astype(np.float64), n) * H, n), int(0.1 / 1000 * FS))[:len(x)] for x in (xL, xR)]
    sc = max(np.abs(ys[0]).max(), np.abs(ys[1]).max()) + 1e-12
    return (ys[0] / sc).astype(np.float32), (ys[1] / sc).astype(np.float32)

def stats(x):
    pk = find_direct(x); a = np.abs(x) / (np.abs(x[pk]) + 1e-12)
    l = pk; r = pk
    while l > 0 and a[l] > 0.2: l -= 1
    while r < len(a) - 1 and a[r] > 0.2: r += 1
    e = np.abs(hilbert(x)); k = int(0.0003 * FS); e = np.convolve(e, np.ones(k) / k, "same"); e = 20 * np.log10(e / (e[pk] + 1e-12) + 1e-6)
    d = C * np.arange(len(x) - pk) / FS / 2; seg = e[pk:]
    band = lambda lo, hi: float(np.median(seg[(d >= lo) & (d < hi)]))
    return dict(width_ms=(r - l) / FS * 1000, b03_06=band(0.3, 0.6), b1_2=band(1, 2), b4_6=band(4, 6), b8_10=band(8, 10))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--win-ms", type=float, default=3.5)
    ap.add_argument("--lam", type=float, default=1e-2); ap.add_argument("--wrong-source", action="store_true"); ap.add_argument("--srcmatch", action="store_true"); A = ap.parse_args()
    tag = (f"mono_audio_srcmatch_w{A.win_ms:g}_l{A.lam:g}" if A.srcmatch else f"mono_audio_deconv_w{A.win_ms:g}_l{A.lam:g}") + ("_wrongsrc" if A.wrong_source else "")
    before, after = [], []; rng = np.random.default_rng(0)
    for man in sorted(glob.glob(os.path.join(A.capture, "*", "mono_audio", "manifest.json"))):
        sdir = os.path.dirname(os.path.dirname(man)); out = os.path.join(sdir, tag); os.makedirs(out, exist_ok=True)
        md = json.load(open(man)); clips = {}; byh = {}
        for e in md:
            y, sr = sf.read(os.path.join(sdir, "mono_audio", e["file"]), dtype="float32"); assert sr == FS; clips[e["file"]] = y[:, 0] if y.ndim > 1 else y
            byh.setdefault(e["heading_deg"], {})[e["ear"]] = e["file"]
        hs = sorted(byh)
        for i, h in enumerate(hs):
            fl, fr = byh[h]["left"], byh[h]["right"]; xl, xr = clips[fl], clips[fr]
            src = None
            if A.wrong_source:                                   # negative control: another heading's source estimate
                ho = hs[(i + rng.integers(1, len(hs))) % len(hs)]; src = direct_segment(clips[byh[ho]["left"]] + clips[byh[ho]["right"]], A.win_ms)[0]
            yl, yr = deconv_pair(xl, xr, A.win_ms, A.lam, srcmatch=A.srcmatch, src=src)
            sf.write(os.path.join(out, fl), yl, FS, subtype="FLOAT"); sf.write(os.path.join(out, fr), yr, FS, subtype="FLOAT")
            for x, y in ((xl, yl), (xr, yr)): before.append(stats(x)); after.append(stats(y))
        shutil.copy(man, os.path.join(out, "manifest.json"))
    agg = lambda L, k: float(np.median([r[k] for r in L]))
    print(f"wrote {tag} for {len(before)} clips")
    print(f"{'stat':10s} {'before':>8s} {'after':>8s}   (median; sim reference: width 0.07 ms, 0.3-0.6 m -31 dB, 1-2 m -19, 4-6 m -27, 8-10 m -31)")
    for k in ("width_ms", "b03_06", "b1_2", "b4_6", "b8_10"): print(f"{k:10s} {agg(before,k):8.2f} {agg(after,k):8.2f}")
