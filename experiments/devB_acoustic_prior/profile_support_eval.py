#!/usr/bin/env python3
"""Joint A x B test (Research Conference decision 2026-12-08): how much depth do Developer B's LABEL-FREE per-heading
range-energy profiles give when fed, with no model, through Developer A's range-support interface and prior-free decoder?

Profiles (B): per heading h (both ears summed), echo-tail energy in 18 bins of one STFT hop (160 samples = 0.571 m one-way)
starting 96 samples after the direct spike -> E_h(b), b = 0..17, range r_b = 0.343 + 0.571 (b + 0.5) m.
Support (A's interface, K = 16 "tof" centres 0.4..10 m): q_h(k) ∝ interp(E_h, r)(c_k)^alpha * c_k^gamma, normalised over k;
each heading's q fills the 8 azimuth cells (of 32) nearest to its yaw (90-degree sector), uniform over the 16 elevation rows.
Decoder (A's `support_baseline.py`): expectation E[d] per cell, bilinear upsampling to 256 x 512; cos-latitude weighted MAE.
References printed from A's VERIFIED_KNOWLEDGE: GT support decoded at 90 deg 0.912 m, direction-free 1.023 m, train-mean map 0.751 m.

  DATA_MODULE=data_0422 OMP_NUM_THREADS=8 python experiments/devB_acoustic_prior/profile_support_eval.py --split val
Variants reported: yaw sign +1 / -1, alpha in {1, 0.5}, gamma in {0, 2} (r^2 spreading compensation), direction-free
(mean of the 4 profiles everywhere). Primary (pre-registered): sign from the M0 check (-1), alpha 1, gamma 0.
"""
import os, sys, json, argparse, math
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, "experiments", "geoprior_20261208"))
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.pop("REPLICA_SPEC_CACHE", None)
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
from core.data import get_data_module
from core.metrics import cos_lat
from range_support import centers
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--K", type=int, default=16)
ap.add_argument("--max-depth", type=float, default=10.0); ap.add_argument("--out", default=""); ap.add_argument("--limit", type=int, default=0)
A = ap.parse_args()
DM = get_data_module(); SR, DIRECT, HOP, NBIN, SKIP, C = 48000, 49, 160, 18, 96, 343.0
yaws = [p[0] for p in DM.POSES["r8"][0::2]]                       # heading yaws (rad), channel order (h0L,h0R,...)

class D(DM._Base):
    def __getitem__(self, i):
        sc, f = self.samples[i]; d, m = self._depth(sc, f); w = DM._load_wave(sc, f, "r8")
        e = w.numpy().astype(np.float64) ** 2; start = DIRECT + SKIP
        prof = np.stack([[e[2*h, start+b*HOP:start+(b+1)*HOP].sum() + e[2*h+1, start+b*HOP:start+(b+1)*HOP].sum() for b in range(NBIN)] for h in range(4)])
        return d, m, torch.from_numpy(prof).float()

ds = D(A.split, "r8")
if A.limit: ds.samples = ds.samples[:A.limit]
r_prof = torch.tensor([0.343 + 0.571 * (b + 0.5) for b in range(NBIN)])                    # m
c = centers(A.K, spacing="tof") * A.max_depth                                              # m, K
az = (torch.arange(32) + 0.5) / 32 * 360.0 - 180.0                                         # deg per azimuth cell
def sector_cells(sign):
    cells = []
    for y in yaws:
        yd = (math.degrees(sign * y) + 180) % 360 - 180
        diff = ((az - yd + 180) % 360) - 180
        cells.append(torch.argsort(diff.abs())[:8])                                        # 8 nearest cells = 90-deg sector
    return cells
def profile_to_q(prof, alpha, gamma):                                                      # prof (B,4,18) -> (B,4,K)
    B = prof.shape[0]
    x = torch.stack([torch.from_numpy(np.interp(c.numpy(), r_prof.numpy(), prof[b, h].numpy(), left=prof[b, h, 0].item(), right=prof[b, h, -1].item()))
                     for b in range(B) for h in range(4)]).float().reshape(B, 4, A.K)
    x = x.clamp_min(1e-20) ** alpha * (c.view(1, 1, -1) ** gamma)
    return x / x.sum(-1, keepdim=True)
def build_support(qh, cells):                                                              # (B,4,K) -> (B,K,16,32)
    B = qh.shape[0]; q = torch.zeros(B, A.K, 16, 32)
    for h in range(4):
        for j in cells[h]: q[:, :, :, j] = qh[:, h, :].unsqueeze(-1)
    return q
wl = cos_lat(256, "cpu").view(1, 1, 256, 1); cK = (c / A.max_depth).view(1, -1, 1, 1)
def mae(P, d, m):
    w = wl * m
    return (((P - d).abs() * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-6) * A.max_depth).tolist()
variants = {f"sign{s:+d}_a{a}_g{g}": (s, a, g) for s in (-1, 1) for a in (1.0, 0.5) for g in (0, 2)}
per = {k: [] for k in variants}; per["direction_free_a1_g0"] = []
cells_cache = {s: sector_cells(s) for s in (-1, 1)}
for d, m, prof in DataLoader(ds, batch_size=32, num_workers=8):
    for k, (s, a, g) in variants.items():
        q = build_support(profile_to_q(prof, a, g), cells_cache[s])
        e = (q * cK).sum(1, keepdim=True)
        per[k] += mae(F.interpolate(e, size=(256, 512), mode="bilinear", align_corners=False), d, m)
    qf = profile_to_q(prof.mean(1, keepdim=True).expand(-1, 4, -1), 1.0, 0).mean(1)       # direction-free: average profile everywhere
    e = (qf.view(-1, A.K, 1, 1) * cK).sum(1, keepdim=True).expand(-1, 1, 16, 32)
    per["direction_free_a1_g0"] += mae(F.interpolate(e, size=(256, 512), mode="bilinear", align_corners=False), d, m)
out = {"split": A.split, "n": len(per["direction_free_a1_g0"]), "K": A.K, "spacing": "tof", "primary": "sign-1_a1.0_g0",
       "mae_m": {k: float(np.mean(v)) for k, v in per.items()},
       "references_from_A_VERIFIED_KNOWLEDGE": {"gt_support_90deg": 0.912, "gt_support_direction_free": 1.023, "gt_support_exact": 0.158, "train_mean_map": 0.751}}
print(json.dumps(out, indent=1))
path = A.out or f"experiments/devB_acoustic_prior/results/profile_support_{A.split}.json"
json.dump(out, open(path, "w"), indent=1); print("wrote", path)
