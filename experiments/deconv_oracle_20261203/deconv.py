#!/usr/bin/env python3
"""Measurement-contract oracle: deconvolve each real ear clip by its own direct arrival.

The training input is an impulse response (band-limited spike at sample 49, then reflections). The real clips are
the raw response to a ~3 ms sweep, never deconvolved, with source / loudspeaker / microphone colouration included.
Without the source waveform, the direct arrival (first `win_ms` after onset) is the best available estimate of
source * speaker * mic, so a Wiener deconvolution by it removes source length and channel-common colouration at once.

  X_d(f) = X(f) conj(D(f)) / (|D(f)|^2 + lam * max|D|^2),  D = spectrum of the end-tapered direct segment.

Library: deconv_direct(x, win_ms, lam, src=None) -> y (same length; direct becomes a spike at the onset).
CLI: write deconvolved copies of every <scene>/mono_audio clip to <scene>/mono_audio_deconv_w<win>_l<lam>/ (plus a
copied manifest.json, so cw_realdata/infer_realdata_main.py --mono-subdir ... runs unchanged) and print
direct-pulse width / band-level statistics before and after.  `--wrong-source` deconvolves each clip by a different
clip's direct segment (negative control).

  python3 experiments/deconv_oracle_20261203/deconv.py --capture cw_realdata/data_main5/hear360_v4_1104 --win-ms 3.5 --lam 1e-2
"""
import os, sys, json, glob, argparse, shutil
from typing import NamedTuple
import numpy as np, soundfile as sf
from scipy.signal import chirp, hilbert
FS = 48000; C = 343.0
def find_direct(x):
    a = np.abs(x); on = int(np.argmax(a > 0.5 * a.max())); return on + int(np.argmax(a[on:on + 48]))


class DirectTemplate(NamedTuple):
    wave: np.ndarray
    origin: int
    onset: int


def direct_segment(x, win_ms, pre_ms=0.1, taper_ms=1.0):
    """Estimate the source from the rising envelope and track its original time coordinates."""
    smooth = min(5, len(x))
    env = np.convolve(np.abs(hilbert(x)), np.ones(smooth) / smooth, mode="same")
    crossing = int(np.argmax(env >= 0.5 * env.max()))
    origin = max(0, crossing - int(pre_ms / 1000 * FS))
    width = int((win_ms + pre_ms) / 1000 * FS)

    # A tapered sweep's first detectable energy precedes its half-height crossing.
    # Use that leading edge for the output alignment, separately from the crop origin.
    amplitude = np.abs(x)
    pre_roll = amplitude[:min(crossing // 2, int(0.0005 * FS))]
    noise = np.median(pre_roll) / 0.6745 if pre_roll.size else 0.0
    start = max(0, crossing - width)
    leading = np.flatnonzero(amplitude[start:crossing + smooth + 1] > max(5 * noise, 1e-3 * amplitude.max()))
    onset = start + int(leading[0]) if leading.size else crossing

    wave = x[origin:origin + width].astype(np.float64)
    taper = min(len(wave), int(taper_ms / 1000 * FS))
    if taper > 1:
        wave[-taper:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper)))
    return DirectTemplate(wave, origin, onset)
_REF = None
def ref_mag(n):
    """|D_sim|(f) on an n-point rfft grid: median direct-window magnitude of 400 Replica training IRs (zero phase)."""
    global _REF
    if _REF is None: z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_ref_direct_mag_48k.npz")); _REF = (z["f"], z["mag"])
    return np.interp(np.fft.rfftfreq(n, 1 / FS), _REF[0], _REF[1])
def _deconv_signals(signals, source, lam, srcmatch):
    n_samples = signals.shape[-1]
    n = 1 << (n_samples + len(source.wave) - 1).bit_length()
    spectrum = np.fft.rfft(source.wave, n)
    power = np.abs(spectrum) ** 2
    if not power.max():
        return np.zeros_like(signals, dtype=np.float32)
    inverse = spectrum.conj() / (power + lam * power.max())
    if srcmatch:
        inverse *= ref_mag(n)
    y = np.fft.irfft(np.fft.rfft(signals, n, axis=-1) * inverse, n, axis=-1)
    y = np.roll(y, source.onset - source.origin, axis=-1)[..., :n_samples]
    return (y / (np.abs(y).max() + 1e-12)).astype(np.float32)


def _source(x, win_ms, src):
    if src is None:
        return direct_segment(x, win_ms)
    return src if isinstance(src, DirectTemplate) else DirectTemplate(np.asarray(src), 0, 0)


def deconv_direct(x, win_ms=3.5, lam=1e-2, src=None, srcmatch=False):
    """Wiener-deconvolve by the direct segment; with srcmatch=True re-shape to the simulated direct-pulse magnitude
    (zero phase), i.e. map real source*speaker*mic onto the training renderer's pulse instead of whitening."""
    return _deconv_signals(x, _source(x, win_ms, src), lam, srcmatch)


def deconv_pair(xL, xR, win_ms=3.5, lam=1e-2, srcmatch=False, src=None):
    """Binaural pair with ONE shared source estimate (direct segment of L+R) and a common output scale, so the
    inter-ear level and spectral differences (ILD / HRTF) survive. Per-ear self-deconvolution would equalise the
    two ears' direct arrivals and destroy the interaural cue the models were trained on."""
    pair = np.stack((xL, xR)).astype(np.float64)
    left, right = _deconv_signals(pair, _source(pair.sum(axis=0), win_ms, src), lam, srcmatch)
    return left, right


def _selfcheck():
    impulse = np.zeros(2048)
    impulse[49] = 1
    for source in (None, np.ones(1)):
        left, right = deconv_pair(impulse, impulse * 0.5, src=source)
        assert all(np.argmax(np.abs(y)) == 49 for y in (left, right, deconv_direct(impulse, src=source)))
    print("Impulse: peak=49 (estimated and supplied source)")

    t = np.arange(int(0.003 * FS)) / FS
    for taper in (0.5, 1.0):
        sweep = chirp(t, 500, t[-1], 20000) * np.hanning(len(t)) ** taper
        signal = np.zeros_like(impulse)
        signal[49:49 + len(sweep)] = sweep
        source = direct_segment(signal, 3.5)
        left, right = deconv_pair(signal, signal * 0.5)
        peak = int(np.argmax(np.abs(left)))
        energy = np.sum(source.wave ** 2) / np.sum(sweep ** 2)
        assert abs(peak - 49) <= 2 and peak == np.argmax(np.abs(right)), (source.origin, source.onset, peak)
        assert energy >= 0.90, energy
        print(f"3 ms chirp (Hann^{taper:g}): origin={source.origin}, peak={peak}, template energy={energy:.1%}")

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
    ap = argparse.ArgumentParser(); mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture"); mode.add_argument("--selfcheck", action="store_true"); ap.add_argument("--win-ms", type=float, default=3.5)
    ap.add_argument("--lam", type=float, default=1e-2); ap.add_argument("--wrong-source", action="store_true"); ap.add_argument("--srcmatch", action="store_true"); A = ap.parse_args()
    if A.selfcheck:
        _selfcheck()
        sys.exit(0)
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
                ho = hs[(i + rng.integers(1, len(hs))) % len(hs)]; src = direct_segment(clips[byh[ho]["left"]] + clips[byh[ho]["right"]], A.win_ms)
            yl, yr = deconv_pair(xl, xr, A.win_ms, A.lam, srcmatch=A.srcmatch, src=src)
            sf.write(os.path.join(out, fl), yl, FS, subtype="FLOAT"); sf.write(os.path.join(out, fr), yr, FS, subtype="FLOAT")
            for x, y in ((xl, yl), (xr, yr)): before.append(stats(x)); after.append(stats(y))
        shutil.copy(man, os.path.join(out, "manifest.json"))
    agg = lambda L, k: float(np.median([r[k] for r in L]))
    print(f"wrote {tag} for {len(before)} clips")
    print(f"{'stat':10s} {'before':>8s} {'after':>8s}   (median; sim reference: width 0.07 ms, 0.3-0.6 m -31 dB, 1-2 m -19, 4-6 m -27, 8-10 m -31)")
    for k in ("width_ms", "b03_06", "b1_2", "b4_6", "b8_10"): print(f"{k:10s} {agg(before,k):8.2f} {agg(after,k):8.2f}")
