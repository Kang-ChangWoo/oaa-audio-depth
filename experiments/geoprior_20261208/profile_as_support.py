"""A x B joint check (HQ 2026-12-08): label-free per-heading range-energy profiles (Developer B,
no model) placed as coarse sector support and scored with the prior-free range-support scorer
(Developer A). CPU only, no learning, depth is used for scoring only.

Per val clip: 4 headings x (L, R) waveforms -> per-heading distribution over range, three label-free
variants: "energy" (tail energy per STFT hop, B's 18 bins, L/R mean), "energy_r2" (same times r^2,
spherical-spreading compensation), "onset" (one-hot at B's first-reflection onset, -20 dB / skip 96,
nearer ear). B's bins are moved onto A's K=16 delay-uniform bins by overlap fraction (area preserving). The four
distributions are laid over the 16x32 direction grid: "sector" = each azimuth takes its nearest
heading (+-45 deg), "hemi" = cos-weighted mix of headings within +-90 deg. Decoding = expectation per
cell + bilinear upsampling (support_baseline.py). Yaw sign = -1, fixed from B's TRAIN-split ILD check.

References with the same layout and decoder: "oracle" = GT depth histogram pooled per heading with
the same weights; controls = profiles of another clip (shuffled), headings rotated by 180 deg, and
the val-mean echo profile (label-free constant).
  REPLICA_ROOT=... DATA_MODULE=data_0422 python experiments/geoprior_20261208/profile_as_support.py [--n 1200]
"""
import os, sys, json, math, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE); os.chdir(REPO)
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ["CUDA_VISIBLE_DEVICES"] = ""      # CPU only: never open a GPU context
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import data_0422 as D
from core.metrics import cos_lat
from range_support import depth_to_support, centers

SR, DIRECT, HOP, NBIN, SKIP, REL_DB, CS = 48000, 49, 160, 18, 96, -20.0, 343.0
K, YAW_SIGN = 16, -1


class _Wave(D._Base):                      # waveform + depth, no augmentation
    def __getitem__(self, i):
        sc, fr = self.samples[i]; d, m = self._depth(sc, fr)
        return D._load_wave(sc, fr, "r8"), d, m


def echo_q(w):
    """w (B,8,T) -> dict variant -> (B,4,K) distributions over A's K range bins."""
    B = w.shape[0]; e = w.double() ** 2
    start = DIRECT + SKIP
    seg = e[..., start:start + NBIN * HOP]
    seg = F.pad(seg, (0, NBIN * HOP - seg.shape[-1])).view(B, 8, NBIN, HOP).sum(-1)       # (B,8,18)
    r = (SKIP + (torch.arange(NBIN) + 0.5) * HOP) * CS / SR / 2.0                           # one-way m
    cK = centers(K, spacing="tof") * 10.0
    # 18 hop bins -> K bins by overlap fraction (area preserving). Nearest-centre assignment put two
    # hop bins into bins 8 and 15 and none into the last one (comb artefact, fixed 2026-12-08).
    be = (SKIP + torch.arange(NBIN + 1) * HOP).double() * CS / SR / 2.0                     # hop-bin edges, m
    st = float(cK[1] - cK[0]); ke = torch.cat([cK - st / 2, cK[-1:] + st / 2]).double()     # K-bin edges, m
    ke[0] = min(float(ke[0]), float(be[0])); ke[-1] = max(float(ke[-1]), float(be[-1]))     # nothing falls outside
    ov = (torch.minimum(be[1:].view(-1, 1), ke[1:].view(1, -1)) - torch.maximum(be[:-1].view(-1, 1), ke[:-1].view(1, -1))).clamp_min(0)
    M = ov / (be[1:] - be[:-1]).view(-1, 1)                                                 # (18,K), rows sum to 1
    assert torch.allclose(M.sum(1), torch.ones(NBIN, dtype=M.dtype))
    en = seg.view(B, 4, 2, NBIN).mean(2)
    out = {"energy": en @ M, "energy_r2": (en * r.double() ** 2) @ M}
    env = F.avg_pool1d(F.pad(e.view(B * 8, 1, -1), (24, 23), mode="constant"), 48, 1).view(B, 8, -1)
    peak = env[..., DIRECT - 5:DIRECT + 6].amax(-1, keepdim=True) + 1e-20
    above = env[..., start:] > peak * 10 ** (REL_DB / 10)
    first = torch.where(above.any(-1), above.float().argmax(-1), torch.full(above.shape[:2], above.shape[-1] - 1))
    on = ((first + SKIP).float() * CS / SR / 2.0).view(B, 4, 2).amin(2)                    # nearer ear, m
    out["onset"] = F.one_hot((on.unsqueeze(-1) - cK.view(1, 1, -1)).abs().argmin(-1), K).double()
    return {k: (v / v.sum(-1, keepdim=True).clamp_min(1e-30)).float() for k, v in out.items()}


def layouts(yaws):
    az = ((torch.arange(32) + 0.5) / 32) * 360.0 - 180.0
    d = (az.view(1, -1) - YAW_SIGN * torch.rad2deg(yaws).view(-1, 1) + 180) % 360 - 180       # (4,32)
    hemi = torch.cos(torch.deg2rad(d)).clamp_min(0)
    sect = F.one_hot(d.abs().argmin(0), 4).t().float()
    return {"sector": sect / sect.sum(0, keepdim=True), "hemi": hemi / hemi.sum(0, keepdim=True)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1200); ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=""); a = ap.parse_args()
    torch.set_num_threads(8)
    yaws = torch.tensor([D.POSES["r8"][2 * h][0] for h in range(4)])
    assert all(D.POSES["r8"][2 * h][0] == D.POSES["r8"][2 * h + 1][0] for h in range(4)), "channel order is not (hL,hR)"
    L = layouts(yaws); ds = _Wave(a.split, "r8")
    g = torch.Generator().manual_seed(0); idx = torch.randperm(len(ds), generator=g)[:a.n].sort().values.tolist()
    Q = {}; DEP = []; MSK = []
    for w, d, m in DataLoader(Subset(ds, idx), batch_size=32, num_workers=12):
        for k, v in echo_q(w).items(): Q.setdefault(k, []).append(v)
        DEP.append(d); MSK.append(m)
    Q = {k: torch.cat(v) for k, v in Q.items()}; DEP = torch.cat(DEP); MSK = torch.cat(MSK); N = DEP.shape[0]
    qgt = depth_to_support(DEP, MSK, K, spacing="tof")                                      # (N,K,16,32)
    lat = (torch.arange(16) + 0.5) / 16 * math.pi - math.pi / 2; wsa = lat.cos().view(1, 1, 16, 1)
    valid = F.avg_pool2d(MSK, 16)                                                            # (N,1,16,32)
    cK = centers(K, spacing="tof").view(1, K, 1, 1); wl = cos_lat(256, "cpu").view(1, 1, 256, 1)
    dcell = F.avg_pool2d(DEP * MSK, 16) / valid.clamp_min(1e-6)

    def mae(qh, lay):                       # qh (N,4,K) -> per-image MAE (m) and per-heading expected range
        qc = torch.einsum("nhk,hw->nkw", qh, L[lay]).unsqueeze(2).expand(-1, -1, 16, -1)
        P = F.interpolate((qc * cK).sum(1, keepdim=True), size=(256, 512), mode="bilinear", align_corners=False)
        w = wl * MSK
        return ((P - DEP).abs() * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-6) * 10.0

    def spear(x, y):
        rk = lambda v: v.flatten().argsort().argsort().float()
        return float(torch.corrcoef(torch.stack([rk(x), rk(y)]))[0, 1])

    res = {"n": N, "split": a.split, "K": K, "yaw_sign": YAW_SIGN, "layouts": {}}
    perm = torch.randperm(N, generator=g)
    for lay, Wt in L.items():
        ww = (Wt.view(1, 4, 1, 1, 32) * wsa.unsqueeze(1) * valid.unsqueeze(1))               # (N,4,1,16,32)
        orc = (qgt.unsqueeze(1) * ww).sum((3, 4)) / ww.sum((3, 4)).clamp_min(1e-6)           # (N,4,K) oracle per heading
        gmean = ((dcell.unsqueeze(1) * ww).sum((3, 4)) / ww.sum((3, 4)).clamp_min(1e-6)).squeeze(-1) * 10.0   # (N,4) m
        r = {"oracle_gt_hist": {"mae_m": float(mae(orc, lay).mean())}}
        for k, q in Q.items():
            ex = (q * cK.view(1, 1, K)).sum(-1) * 10.0
            r[k] = {"mae_m": float(mae(q, lay).mean()),
                    "mae_m_shuffled_clip": float(mae(q[perm], lay).mean()),
                    "mae_m_headings_rot180": float(mae(q.roll(2, 1), lay).mean()),
                    "mae_m_mean_profile": float(mae(q.mean(0, keepdim=True).expand_as(q), lay).mean()),
                    "tv_to_oracle": float(0.5 * (q - orc).abs().sum(-1).mean()),
                    "tv_to_oracle_shuffled": float(0.5 * (q[perm] - orc).abs().sum(-1).mean()),
                    "spearman_range_vs_gt_sector_mean": spear(ex, gmean),
                    "spearman_within_clip_centered": spear(ex - ex.mean(1, keepdim=True), gmean - gmean.mean(1, keepdim=True)),
                    "mean_expected_range_m": float(ex.mean()), "gt_sector_mean_m": float(gmean.mean())}
        res["layouts"][lay] = r
    print(json.dumps(res, indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
