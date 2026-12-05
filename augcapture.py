"""Capture-defect augmentation for sim->real robustness (env-gated: AUG_CAPTURE=1; off -> byte-identical no-op).

Cycle 8 (experiments/simgap_oracle_20261203) showed that the two defects of the real captures -- an un-deconvolved
~3 ms sweep excitation and a non-decaying noise floor -- each alone drive the paper checkpoints below the
train-mean prior. This module exposes the training pipeline to those defects (domain randomisation) so a
fine-tuned model can be tested for robustness to them. Applied to each binaural pair's waveform before the STFT.

  AUG_CAPTURE=1            on
  AUG_CAPTURE_P=0.7        fraction of pairs augmented (rest pass clean: anti-forgetting)
  AUG_FLOOR_DB=-45,-22     uniform range of the floor rms, dB re the pair direct peak (real captures ~ -26 rms, -24 envelope)
  AUG_SWEEP_MS=0,3         uniform range of the excitation length in ms (0 = impulse, real ~ 3)
  AUG_SWEEP_P=0.5          probability of applying the sweep convolution
  The data module sets augcapture._ACTIVE=False while serving val/test items, so validation and checkpoint
  selection see clean inputs (bug found 2026-12-05: cycle-9/16 val curves were measured on augmented inputs).
  AUG_TAIL_DB=<lo>,<hi>    uniform pair-shared gain in dB from sample 97 onward, before floor noise
                         unset leaves the waveform and random draws unchanged
  AUG_CAPTURE_V2=1         ordering fix (Codex audit item 8, 2026-12-05): the tail gain is applied to the clean IR
                         BEFORE the excitation convolution (so the sweep cannot be amplified by it), and the floor
                         noise starts after the smeared direct response (sample 97 + sweep length) instead of at 97.
                         Off (default) keeps V1 byte-identical, including the order of the random draws.
"""
import os
import numpy as np
import torch

_ON = os.environ.get("AUG_CAPTURE", "0") == "1"
_P = float(os.environ.get("AUG_CAPTURE_P", "0.7"))
_FLOOR = tuple(float(v) for v in os.environ.get("AUG_FLOOR_DB", "-45,-22").split(","))
_SWEEP = tuple(float(v) for v in os.environ.get("AUG_SWEEP_MS", "0,3").split(","))
_SWEEP_P = float(os.environ.get("AUG_SWEEP_P", "0.5"))
_TAIL = tuple(map(float, os.environ["AUG_TAIL_DB"].split(","))) if "AUG_TAIL_DB" in os.environ else None
_V2 = os.environ.get("AUG_CAPTURE_V2", "0") == "1"
_FS = 48000; _DIRECT_END = 97


_ACTIVE = True   # set False by the data module for val/test datasets (augmentation is train-time only)


def enabled():
    return _ON and _ACTIVE


def _sweep(ms):
    from scipy.signal import chirp
    n = max(2, int(ms / 1000 * _FS)); t = np.arange(n) / _FS
    sw = chirp(t, 500, t[-1], 20000, method="linear") * np.hanning(n) ** 0.5
    return (sw / (np.abs(sw).max() + 1e-12)).astype(np.float32)


def aug_wave(wav2):
    """wav2 (C, WINDOW) peak-normed pair -> optionally sweep-smeared and floor-added, pair peak re-normed."""
    if torch.rand(1).item() > _P:
        return wav2
    w = wav2.clone()
    if _V2 and _TAIL is not None:                                   # V2: tail gain on the clean IR, before the excitation
        tail_db = _TAIL[0] + (_TAIL[1] - _TAIL[0]) * torch.rand(1).item()
        w[:, _DIRECT_END:] *= 10 ** (tail_db / 20)
    sweep_len = 0
    if torch.rand(1).item() < _SWEEP_P:
        ms = _SWEEP[0] + (_SWEEP[1] - _SWEEP[0]) * torch.rand(1).item()
        if ms > 0.05:
            from scipy.signal import fftconvolve
            sw = _sweep(ms); sweep_len = len(sw)
            y = np.stack([fftconvolve(c, sw)[: w.shape[1]] for c in w.numpy()])
            w = torch.from_numpy(y.astype(np.float32))
    pk = w.abs().max().clamp_min(1e-8)
    if (not _V2) and _TAIL is not None:                             # V1 order: tail gain after the excitation (kept as is)
        tail_db = _TAIL[0] + (_TAIL[1] - _TAIL[0]) * torch.rand(1).item()
        w[:, _DIRECT_END:] *= 10 ** (tail_db / 20)
    lvl_db = _FLOOR[0] + (_FLOOR[1] - _FLOOR[0]) * torch.rand(1).item()
    onset = _DIRECT_END + (sweep_len if _V2 else 0)                 # V2: floor starts after the smeared direct response
    nz = torch.randn_like(w) * (10 ** (lvl_db / 20)) * pk; nz[:, :onset] = 0
    w = w + nz
    w = w / w.abs().max().clamp_min(1e-8) * pk                     # keep the pair's original peak (training contract)
    return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
