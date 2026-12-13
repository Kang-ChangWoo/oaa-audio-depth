"""Single-capture Replica Ambisonic beam spectrograms for ambi_20261213."""
import hashlib
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import data_0422 as replica

H, W, MAX_DEPTH = replica.H, replica.W, replica.MAX_DEPTH
N_FFT, WIN, HOP, WINDOW = 512, 400, 160, 2799
_HANN = torch.hann_window(WIN)
_CONVENTION = Path(__file__).resolve().parent / "experiments/ambi_20261213/convention.json"
IN_CH = {f"amb{order}": (order + 1) ** 2 for order in range(6)} | {"amb5h": 11}
MODES = tuple(IN_CH)
# Match r8 stackall's surviving front-left pose. Beams carry direction in their plane order.
POSES = {mode: [(0.0, -1.0)] for mode in MODES}
# The legacy stackall interface takes channel descriptors even though it returns the planes as-is.
_CH = {mode: [(plane, 0) for plane in range(count)] for mode, count in IN_CH.items()}


def _mode(order, horiz):
    return f"amb{order}{'h' if horiz else ''}"


def _input_config(mode):
    order = int(os.environ.get("AMBI_ORDER", "5"))
    horiz = int(os.environ.get("AMBI_HORIZ", "0"))
    if order not in range(6) or horiz not in (0, 1) or (horiz and order != 5):
        raise ValueError("AMBI_ORDER must be 0..5 and AMBI_HORIZ=1 requires order 5")
    if mode is not None and mode != _mode(order, horiz):
        raise ValueError(f"data mode {mode!r} disagrees with AMBI_ORDER={order}, AMBI_HORIZ={horiz}")
    if os.environ.get("R0422_SPLIT", "off3") != "off3":
        raise ValueError("data_ambi requires the Replica off3 split")
    try:
        raw = _CONVENTION.read_bytes()
    except FileNotFoundError:
        if os.environ.get("AMBI_ALLOW_PLACEHOLDER") != "1":
            raise FileNotFoundError(f"{_CONVENTION.name} is missing; X1 must freeze a convention first") from None
        return order, horiz, "placeholder", {"normalization": "N3D", "axis_sh_to_zero_yaw_erp": np.eye(3),
                                             "frame": "agent_turning"}
    return order, horiz, hashlib.sha256(raw).hexdigest(), json.loads(raw)


def checkpoint_input(mode):
    """Describe the preprocessing that must be reproduced from a checkpoint."""
    order, horiz, digest, _ = _input_config(mode)
    return {"ambi_order": order, "ambi_horiz": horiz, "ambi_convention_sha256": digest}


@lru_cache(maxsize=None)
def _cache_array(root, scene, kind, shape):
    path = root / f"{scene}_{kind}.npy"
    array = np.load(path, allow_pickle=False)
    if array.dtype != np.float32 or array.shape != shape:
        raise ValueError(f"{path}: expected float32 {shape}, got {array.dtype} {array.shape}")
    return torch.from_numpy(array)


def _directions(count, horiz):
    index = np.arange(count)
    az = index * (2 * np.pi / count if horiz else np.pi * (3 - np.sqrt(5)))
    y = np.zeros(count) if horiz else 1 - 2 * (index + 0.5) / count
    r = np.sqrt(1 - y ** 2)
    return np.column_stack((r * np.sin(az), y, r * np.cos(az)))  # +y up, +z front


def _world_yaws(scene, count):
    path = Path(os.environ["AMBI_ROOT"]) / scene / "locations.json"
    rows = json.loads(path.read_bytes())
    if [row["step_idx"] for row in rows] != list(range(count)):
        raise ValueError(f"{path}: locations and cache steps disagree")
    # Habitat stores wxyz and faces -z. A +y rotation turns it toward ERP left.
    q = np.array([row["rotation"] for row in rows])
    if q.shape != (count, 4) or not np.allclose(q[:, [1, 3]], 0, atol=1e-7):
        raise ValueError(f"{path}: expected yaw-only wxyz rotations")
    return -2 * np.arctan2(q[:, 2], q[:, 0])


class RotSet(replica._Base):
    def __init__(self, split, mode=None):
        order, horiz, _, convention = _input_config(mode)
        self.split, self.mode = split, _mode(order, horiz)
        self.samples = replica._index(split)
        # amb5h (README amendment 1): 11 full order-5 beams on the horizon ring. The stored polar axis is
        # not the vertical (X1), so raw sectoral channels are not a horizontal subset.
        self.channels = slice((order + 1) ** 2)
        self.beams = {}
        self.yaw_keys = {}
        if order:
            self._setup_beams(order, horiz, convention)
        root = Path(os.environ["AMBI_CACHE"])
        # Populate these in the parent. Forked workers inherit the same pages and only read them.
        counts = Counter(scene for scene, _ in self.samples)
        self.audio = {s: _cache_array(root, s, "ambi5", (n, 36, 4096)) for s, n in counts.items()}
        self.depth = {s: _cache_array(root, s, "depth", (n, H, W)) for s, n in counts.items()}

    def _setup_beams(self, order, horiz, convention):
        from experiments.ambi_20261213.sh import beam_matrix

        frame = convention["frame"]
        axis = np.asarray(convention.get("axis_sh_to_zero_yaw_erp", convention.get("axis_matrix")), dtype=np.float64)
        norm = convention["normalization"]
        if (frame not in ("agent", "agent_turning", "world", "world_fixed") or norm not in ("N3D", "SN3D")
                or axis.shape != (3, 3) or not np.allclose(axis.T @ axis, np.eye(3))):
            raise ValueError("invalid X1 Ambisonic convention")
        dirs = _directions(IN_CH[self.mode], horiz)
        if frame in ("world", "world_fixed"):
            for scene, count in Counter(scene for scene, _ in self.samples).items():
                self.yaw_keys[scene] = [round(float(yaw % (2 * np.pi)), 12) for yaw in _world_yaws(scene, count)]
        yaws = {yaw for keys in self.yaw_keys.values() for yaw in keys} or {0.0}
        for yaw in yaws:
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            # Row-vector form of SH <- zero-yaw ERP <- current front ERP.
            weights = beam_matrix(dirs @ rotation.T @ axis, order, norm)[:, self.channels]
            self.beams[yaw] = torch.as_tensor(weights, dtype=torch.float32)

    def _depth(self, scene, front):
        depth = self.depth[scene][front].unsqueeze(0)
        return depth, (depth > 0).float()  # normalized/clipped cache; builder verifies mask recovery

    def __getitem__(self, i):
        scene, front = self.samples[i]
        wave = self.audio[scene][front, self.channels, :WINDOW]
        if self.beams:
            yaw = self.yaw_keys[scene][front] if self.yaw_keys else 0.0
            wave = self.beams[yaw] @ wave
        spec = replica._stft_mag_unaugmented(wave, N_FFT, WIN, HOP, _HANN)
        depth, mask = self._depth(scene, front)
        return {"spec": spec, "depth": depth, "mask": mask, "idx": i}


def loader(split, batch_size, shuffle, num_workers, mode=None, *_ignore, **kwargs):
    return DataLoader(RotSet(split, mode), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=shuffle, pin_memory=True,
                      multiprocessing_context="fork" if num_workers else None,
                      **{k: v for k, v in kwargs.items() if k in ("worker_init_fn", "generator")})
