"""Replica r8 spectrograms from one order-5 Ambisonic capture per sample."""

import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import data_0422 as replica

H, W, MAX_DEPTH = replica.H, replica.W, replica.MAX_DEPTH
N_FFT, WIN, HOP, WINDOW = 512, 400, 160, 2799
_HANN = torch.hann_window(WIN)
MODES = ("r8",)
IN_CH = {"r8": replica.IN_CH["r8"]}
POSES = {"r8": replica.POSES["r8"]}
_CH = {"r8": replica._CH["r8"]}


def scene_cache(root, scene, count):
    path = root / f"{scene}_ssyn8.npy"
    audio = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = (count, IN_CH["r8"], WINDOW)
    if audio.dtype != np.float32 or audio.shape != expected:
        raise ValueError(f"{path}: expected float32 {expected}, got {audio.dtype} {audio.shape}")
    return audio


class RotSet(replica._Base):
    def __init__(self, split, mode=None):
        mode = "r8" if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"data_ssyn only supports r8, got {mode!r}")
        if (replica.N_FFT, replica.WIN, replica.HOP, replica.WINDOW) != (N_FFT, WIN, HOP, WINDOW):
            raise ValueError("data_ssyn requires the registered Replica STFT settings")
        super().__init__(split, mode)
        root = Path(os.environ["AMBI_CACHE"])
        self.audio = {scene: scene_cache(root, scene, count)
                      for scene, count in Counter(scene for scene, _ in self.samples).items()}

    def __getitem__(self, i):
        scene, front = self.samples[i]
        wave = torch.from_numpy(self.audio[scene][front].copy())
        spec = replica._stft_mag_unaugmented(wave, N_FFT, WIN, HOP, _HANN)
        depth, mask = self._depth(scene, front)
        return {"spec": spec, "depth": depth, "mask": mask, "idx": i}


def loader(split, batch_size, shuffle, num_workers, mode=None, *_ignore, **kwargs):
    return DataLoader(RotSet(split, mode), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=shuffle, pin_memory=True,
                      multiprocessing_context="fork" if num_workers else None,
                      **{k: v for k, v in kwargs.items() if k in ("worker_init_fn", "generator")})
