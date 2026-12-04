"""Excitation-normalised input (env-gated: EXC_NORM=1; off -> byte-identical no-op).

Cycles 6/8/11 (experiments/simgap_oracle_20261203, deconv_oracle_20261203): the paper models are tied to the
renderer's 0.07 ms direct pulse -- a 0.5 ms raw chirp response already costs OAA f 1.3 -- and a pair-wise Wiener
deconvolution by the shared direct arrival (L+R, common scale, so ILD/HRTF survive) is near-identity for the
geometry but changes the fine spectrum enough to cost f 0.36 when applied only at test time. Applying the same
operation in TRAINING makes the input contract independent of source / loudspeaker / microphone pulse shape.

  EXC_NORM=1          on (applied to every binaural pair before the STFT, train and eval alike)
  EXC_NORM_WIN_MS=3.5 direct-segment length used as the source estimate
  EXC_NORM_LAM=1e-2   Wiener regularisation (relative to max |D|^2)
  EXC_NORM_SRCMATCH=0 1 = re-shape to the simulated direct-pulse magnitude instead of whitening
"""
import os, sys
import numpy as np
import torch

_ON = os.environ.get("EXC_NORM", "0") == "1"
_WIN = float(os.environ.get("EXC_NORM_WIN_MS", "3.5")); _LAM = float(os.environ.get("EXC_NORM_LAM", "1e-2"))
_SM = os.environ.get("EXC_NORM_SRCMATCH", "0") == "1"


def enabled():
    return _ON


def norm_pair(wav2):
    """wav2 (2, N) float tensor (one binaural pair, direct near the start) -> excitation-normalised pair."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments", "deconv_oracle_20261203"))
    from deconv import deconv_pair
    l, r = deconv_pair(wav2[0].numpy().astype(np.float64), wav2[1].numpy().astype(np.float64), _WIN, _LAM, srcmatch=_SM)
    return torch.nan_to_num(torch.from_numpy(np.stack([l, r])), nan=0.0, posinf=0.0, neginf=0.0)
