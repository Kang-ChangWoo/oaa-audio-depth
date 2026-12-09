"""How much of a depth map can K planes hold?  Upper bound for a "placement by plane assignment" decoder
(echo labelling / image-source idea). CPU, GT depth only, no model.
Per image: sequential RANSAC fits K planes to the 3-D points of the GT panorama (64x128 grid); every pixel
then takes, among the K planes, the ray-plane intersection range closest to its GT (ORACLE assignment, so
this is the best such a decoder could ever do with K planes). Reports cos-latitude weighted MAE (m).
Both readings of the stored depth are tried: "radial" (range along the ray) and "face" (cubemap z-depth,
range = d / max|dir component|); the one in which walls are planar gives the lower error.
  DATA_MODULE=data_0422 python experiments/geoprior_20261208/plane_oracle.py [--split val] [--every 20]
"""
import os, sys, json, math, argparse
os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
import torch
import torch.nn.functional as F
from core.data import get_data_module

ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--every", type=int, default=20)
ap.add_argument("--out", default=None); a = ap.parse_args()
torch.manual_seed(0)
DM = get_data_module(); ds = DM._Base(a.split, "r8"); h, w = 64, 128
el = (torch.arange(h) + 0.5) / h * math.pi - math.pi / 2; az = (torch.arange(w) + 0.5) / w * 2 * math.pi - math.pi
E, A = torch.meshgrid(el, az, indexing="ij")
D3 = torch.stack([torch.cos(E) * torch.sin(A), torch.sin(E), torch.cos(E) * torch.cos(A)], -1).reshape(-1, 3)
wl = torch.cos(E).reshape(-1); fc = D3.abs().max(-1)[0]
KS = [1, 3, 6, 10, 20, 40]; res = {c: {k: [] for k in KS} for c in ("radial", "face")}; meanmap = {c: [] for c in res}
for i in range(0, len(ds), a.every):
    sc, fr = ds.samples[i]; dep, m = ds._depth(sc, fr)
    d = F.interpolate(dep.view(1, 1, *dep.shape[-2:]), (h, w), mode="nearest").reshape(-1) * 10.0
    mk = F.interpolate(m.view(1, 1, *m.shape[-2:]).float(), (h, w), mode="nearest").reshape(-1) > 0
    for conv in res:
        r = d if conv == "radial" else d / fc
        P = D3 * r[:, None]; ww = wl * mk
        best = torch.full_like(r, 1e9); left = mk.clone(); k = 0
        while k < max(KS):
            idx = left.nonzero().squeeze(1)
            if len(idx) >= 3:
                tri = idx[torch.randint(len(idx), (300, 3))]
                n = torch.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]], dim=-1)
                n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-9); c = (n * P[tri[:, 0]]).sum(-1)
                inl = ((P[idx] @ n.T - c).abs() < 0.05)                     # 5 cm
                j = inl.sum(0).argmax(); sel = idx[inl[:, j]]
                if len(sel) >= 3:                                            # least-squares refit on the inliers
                    q = P[sel]; mu = q.mean(0); _, _, V = torch.linalg.svd(q - mu); nn_ = V[-1]; cc = float(nn_ @ mu)
                else:
                    nn_, cc = n[j], float(c[j])
                rp = cc / (D3 @ nn_); rp = torch.where(rp > 0.05, rp, torch.full_like(rp, 1e9))
                best = torch.where((rp - r).abs() < (best - r).abs(), rp, best)
                left = left & ~((P @ nn_ - cc).abs() < 0.05)
            k += 1
            if k in KS:
                res[conv][k].append(float((((best.clamp(max=20.0) - r).abs()) * ww).sum() / ww.sum()))
        meanmap[conv].append(float(((r - (r * ww).sum() / ww.sum()).abs() * ww).sum() / ww.sum()))
out = {"split": a.split, "n_images": len(meanmap["radial"]), "grid": [h, w], "inlier_m": 0.05,
       "mae_m_by_K": {c: {k: sum(v) / len(v) for k, v in res[c].items()} for c in res},
       "mae_m_constant_range_per_image": {c: sum(v) / len(v) for c, v in meanmap.items()}}
print(json.dumps(out, indent=1))
if a.out: json.dump(out, open(a.out, "w"), indent=1)
