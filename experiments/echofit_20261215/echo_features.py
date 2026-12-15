"""Raw-waveform envelopes in data_0422 r8 order and train-only delay calibration.

On the 24 E1 train calibration clips, the 48 direct peaks were at samples 47
(12) and 49 (36). The common origin is sample 49. At six distinct positions,
the first residual crossings at amplitude 0.025 were within 17 samples of
49 + 2 * range * 48000 / 343 for the nearest surface. This is an onset proxy.
"""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from model.oaa import _dir_pe

SR, SPEED, WIN, HOP = 48_000, 343.0, 192, 35
RANGE_LIMIT = 10.0
BIN_METRES = SPEED * HOP / (2 * SR)
BINS = round(RANGE_LIMIT / BIN_METRES) + 1
BANDS = ((1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))
WINDOW = torch.hann_window(WIN)
FREQ = torch.fft.rfftfreq(WIN, 1 / SR)
BAND_WEIGHTS = torch.stack([(FREQ >= lo) & (FREQ < hi) for lo, hi in BANDS]).float()
BAND_WEIGHTS /= WINDOW.square().sum()
REPO = Path(__file__).resolve().parents[2]


def output_root():
    root = Path(os.environ["OUT_DIR"]).resolve()
    if root.is_relative_to(REPO):
        raise ValueError("OUT_DIR must be outside the checkout")
    return root


def write_json(path, record):
    """Publish a complete JSON, refusing to replace an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent) as temp:
        json.dump(record, temp, indent=2, allow_nan=False)
        temp.write("\n")
        temp.flush()
        os.link(temp.name, path)


def raw_pair(dm, scene, front, frames):
    path = Path(dm.ROOT) / scene / "audio_wav" / f"audio_{front:03d}.wav"
    audio, sr = sf.read(path, frames=frames, dtype="float32", always_2d=True)
    if sr != SR or audio.shape != (frames, 2):
        raise ValueError("expected a complete 48 kHz stereo waveform")
    return torch.from_numpy(audio.T.copy())


def log_envelope(wave, origin):
    # Frame k is centred at the direct peak + k * HOP, with constant padding before sample 0.
    first = origin - WIN // 2
    frames = F.pad(wave, (max(0, -first), 0))[..., max(0, first):].unfold(-1, WIN, HOP)
    if frames.size(-2) < BINS:
        raise ValueError("waveform does not cover the registered echo window")
    power = torch.fft.rfft(frames[..., :BINS, :] * WINDOW).abs().square()
    return (BAND_WEIGHTS @ power.transpose(-1, -2)).clamp_min(1e-12).log()


def calibration_samples(samples):
    scenes = list(dict.fromkeys(scene for scene, _ in samples))
    chosen = [(scene, front) for scene in scenes[::2] for front in range(76, 80)]
    if len(chosen) != 24 or not set(chosen) <= set(samples):
        raise ValueError("expected 24 calibration clips from the 12 off3 train scenes")
    return chosen


def calibrate(dm, train_samples):
    chosen = calibration_samples(train_samples)
    wave = torch.stack([raw_pair(dm, scene, front, 512) for scene, front in chosen])
    peaks = wave[..., :96].abs().argmax(-1)
    origin = int(peaks.median())
    hist = torch.bincount(peaks.flatten())

    # A check of the reflected arrival, separate from the direct-peak measurement.
    # Subtract the common waveform and compare the first 0.025-amplitude crossing after
    # sample 95 against the nearest valid cubemap surface. This is an onset proxy.
    grouped = wave.reshape(-1, 4, 2, wave.size(-1))
    residual = (grouped - grouped.quantile(0.5, dim=0)).abs().amax((1, 2))
    factor = _dir_pe(dm.H, dm.W, "cpu")[:, :3].abs().amax(-1).view(dm.H, dm.W)
    checks = []
    train = dm._Base("train", "r8")
    for (scene, front), curve in zip(chosen[::4], residual, strict=True):
        z, _ = train._depth(scene, front)
        radial = z[0] * dm.MAX_DEPTH / factor
        nearest = float(radial[radial > 0].min())
        expected = origin + 2 * SR * nearest / SPEED
        crossings = (curve[96:] >= 0.025).nonzero().flatten()
        observed = 96 + int(crossings[0]) if crossings.numel() else None
        checks.append({"sample": [scene, front], "nearest_range_m": nearest,
                       "expected_sample": expected, "observed_sample": observed,
                       "observed_minus_expected_samples": None if observed is None
                       else observed - expected})
    return {"split": "train", "clips": len(chosen), "direct_origin_samples": origin,
            "direct_peak_counts": {str(i): int(n) for i, n in enumerate(hist) if n},
            "bin_metres": BIN_METRES, "bins": BINS, "round_trip_metres_per_second": SPEED,
            "check_note": "First absolute residual >= 0.025 after sample 95, following subtraction "
                          "of the channelwise median waveform across six positions. Approximate "
                          "monostatic check. Ear spacing, excitation and threshold affect onset.",
            "nearest_surface_checks": checks}
