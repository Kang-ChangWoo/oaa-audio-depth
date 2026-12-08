"""Prior-free reference for the range-support interface (CPU, no model, no audio).

How well does the support alone give depth, with NO learned prior? Per angular resolution of
the support (exact, Gaussian sigma 1/2/4/8 cells, direction-free), decode by the expectation of
q per direction cell and bilinear upsampling (the "peak + upsampling" reference of transient-
histogram work, RELATED_WORK.md). The stage-1 decoder's ceiling minus these numbers is what the
geometry prior adds. Also prints the constant baselines: train-mean depth map and train-mean scalar.
  DATA_MODULE=data_0422 python experiments/geoprior_20261208/support_baseline.py [--K 16] [--spacing tof] [--split val]
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE); os.chdir(REPO)
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from core.data import get_data_module
from core.metrics import cos_lat
from range_support import depth_to_support, angular_blur, centers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=16); ap.add_argument("--spacing", default="tof"); ap.add_argument("--kind", default="hist")
    ap.add_argument("--split", default="val"); ap.add_argument("--max-depth", type=float, default=10.0)
    a = ap.parse_args()
    DM = get_data_module()

    class D(DM._Base):
        def __getitem__(self, i):
            sc, f = self.samples[i]; d, m = self._depth(sc, f); return d, m

    wl = cos_lat(256, "cpu").view(1, 1, 256, 1)
    s = torch.zeros(1, 256, 512); n = torch.zeros(1, 256, 512)
    for d, m in DataLoader(D("train", "r8"), batch_size=64, num_workers=8):
        s += (d * m).sum(0); n += m.sum(0)
    mean_map = (s / n.clamp_min(1)).unsqueeze(0); mean_scalar = float((s * wl[0]).sum() / (n * wl[0]).sum())
    sigs = [0.0, 1, 2, 4, 8, 1e6]; c = centers(a.K, spacing=a.spacing).view(1, -1, 1, 1)
    per = {f"support_sigma_{x:g}": [] for x in sigs}; per["train_mean_map"] = []; per["train_mean_scalar"] = []

    def mae(P, d, m):
        w = wl * m
        return (((P - d).abs() * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-6) * a.max_depth).tolist()

    for d, m in DataLoader(D(a.split, "r8"), batch_size=32, num_workers=8):
        q = depth_to_support(d, m, a.K, spacing=a.spacing, kind=a.kind)
        for x in sigs:
            qq = q if x == 0 else angular_blur(q, *(torch.full((q.size(0),), float(x)),) * 2)
            e = (qq * c).sum(1, keepdim=True)
            per[f"support_sigma_{x:g}"] += mae(F.interpolate(e, size=(256, 512), mode="bilinear", align_corners=False), d, m)
        per["train_mean_map"] += mae(mean_map.expand_as(d), d, m)
        per["train_mean_scalar"] += mae(torch.full_like(d, mean_scalar), d, m)
    out = {"split": a.split, "kind": a.kind, "K": a.K, "spacing": a.spacing, "n": len(per["train_mean_map"]),
           "mae_m": {k: sum(v) / len(v) for k, v in per.items()}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
