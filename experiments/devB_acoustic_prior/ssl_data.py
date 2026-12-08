"""Unpaired echo pool for the Developer-B acoustic prior (DESIGN.md §2).

Items are (dataset, scene, front) triples from the TRAIN split of `data_0422` (Replica off3) and/or
`data_mp3d` (Matterport3D); only the waveform is read -- depth files are never opened (asserted by
construction: this module imports no depth loader). Each item returns the r8 group spectrogram
(8, 256, 512) exactly as the reference loaders compute it (each dataset's own STFT / WINDOW), plus the
label-free targets computed from the waveform:

  onset   (8,)    first-reflection one-way range in metres per channel: first sample after the direct
                  spike (sample 49) + SKIP whose 1 ms energy envelope exceeds REL_DB below the direct peak
                  (M0 calibration: -20 dB / skip 96 -> Spearman 0.93 vs the nearest surface, 200 train clips)
  profile (8,18)  log10 energy of the echo tail in 18 bins of one STFT hop (160 samples = 0.57 m one-way)
  ild     (4,8)   per heading, 8 frequency bands: mean log1p|L| - mean log1p|R| over the band and time

Optional +-gain_db global gain jitter is applied to the waveform before both the spectrogram and the
targets (so the targets stay self-consistent with the input).
"""
import os, sys, math
import numpy as np, torch
from torch.utils.data import Dataset

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
import data_0422 as DR          # Replica
import data_mp3d as DM          # Matterport3D

SR, DIRECT, HOP, NBIN, SKIP, REL_DB, NBAND, C_SOUND = 48000, 49, 160, 18, 96, -20.0, 8, 343.0
MODULES = {"replica": DR, "mp3d": DM}


def envelope_energy(w, k=48):
    e = w.astype(np.float64) ** 2
    return np.convolve(e, np.ones(k) / k, mode="same")


def onset_range_m(w, rel_db=REL_DB, skip=SKIP):
    e = envelope_energy(w)
    peak = e[DIRECT - 5: DIRECT + 6].max() + 1e-20
    start = DIRECT + skip
    above = np.nonzero(e[start:] > peak * 10 ** (rel_db / 10))[0]
    n = start + above[0] if len(above) else len(e) - 1
    return (n - DIRECT) * C_SOUND / SR / 2.0


def range_profile_log(w, skip=SKIP):
    e = w.astype(np.float64) ** 2
    start = DIRECT + skip
    bins = [e[start + b * HOP: start + (b + 1) * HOP].sum() for b in range(NBIN)]
    return np.log10(np.array(bins) + 1e-12)


def band_ild(spec):
    """spec (8, F, T) magnitude -> (4, NBAND) ILD in log1p units, channel order (h0L, h0R, h1L, ...)."""
    x = torch.log1p(spec)
    F = x.shape[1]
    out = torch.zeros(spec.shape[0] // 2, NBAND)
    edges = torch.linspace(0, F, NBAND + 1).long()
    for h in range(spec.shape[0] // 2):
        for b in range(NBAND):
            lo, hi = int(edges[b]), int(edges[b + 1])
            out[h, b] = x[2 * h, lo:hi].mean() - x[2 * h + 1, lo:hi].mean()
    return out


class EchoPool(Dataset):
    def __init__(self, sources=("replica", "mp3d"), split="train", mode="r8", gain_db=3.0):
        self.items = []
        for s in sources:
            M = MODULES[s]
            self.items += [(s, sc, fr) for sc, fr in M._index(split)]
        self.mode, self.gain_db, self.split = mode, float(gain_db), split
        self.poses = {s: MODULES[s].POSES[mode] for s in sources}
        # the pose lists must agree across sources (same channel layout), otherwise one pose list is wrong
        vals = list(self.poses.values())
        for v in vals[1:]:
            assert all(abs(a[0] - b[0]) < 1e-9 and a[1] == b[1] for a, b in zip(v, vals[0])), "pose lists differ across sources"
        self.view_pose = vals[0]

    def __len__(self):
        return len(self.items)

    def counts(self):
        c = {}
        for s, _, _ in self.items:
            c[s] = c.get(s, 0) + 1
        return c

    def __getitem__(self, i):
        src, sc, fr = self.items[i]
        M = MODULES[src]
        wave = M._load_wave(sc, fr, self.mode)                              # (8, WINDOW) float32
        if self.gain_db > 0 and self.split == "train":
            g = 10 ** (float(torch.empty(1).uniform_(-self.gain_db, self.gain_db)) / 20)
            wave = wave * g
        spec = M._stft_mag(wave)                                             # (8, 256, 512), dataset's own STFT
        w = wave.numpy()
        onset = torch.tensor([onset_range_m(w[c]) for c in range(w.shape[0])], dtype=torch.float32)
        profile = torch.tensor(np.stack([range_profile_log(w[c]) for c in range(w.shape[0])]), dtype=torch.float32)
        ild = band_ild(spec)
        return {"spec": spec, "onset": onset, "profile": profile, "ild": ild, "src": 0 if src == "replica" else 1, "idx": i}


def pool_stats(ds, n=256, seed=0, workers=4):
    """Mean/std of every target (and of the log1p token-grid spectrogram) over n random items; for z-scoring."""
    from torch.utils.data import DataLoader, Subset
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()
    ld = DataLoader(Subset(ds, idx), batch_size=8, num_workers=workers)
    acc = {k: [] for k in ("onset", "profile", "ild")}; tok = []
    for b in ld:
        for k in acc:
            acc[k].append(b[k])
        tok.append(torch.nn.functional.avg_pool2d(torch.log1p(b["spec"]), 4))
    st = {}
    for k, v in acc.items():
        v = torch.cat(v)                      # (n, 8[,18]) / (n, 4, 8)
        dims = tuple(range(v.dim() - 1)) if k != "onset" else (0, 1)
        st[k + "_mean"] = v.mean(dims, keepdim=False).reshape(-1)
        st[k + "_std"] = v.std(dims, keepdim=False).reshape(-1).clamp_min(1e-3)
    tok = torch.cat(tok)
    st["tok_mean"] = tok.mean().reshape(1); st["tok_std"] = tok.std().reshape(1).clamp_min(1e-3)
    return st
