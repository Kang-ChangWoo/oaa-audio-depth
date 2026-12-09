"""Train-set mean of the loader's phase planes per channel -> the constant planes of the heading-label
control (train_geo.py --ipd-const). CPU only.
  DATA_MODULE=data_0422 python experiments/geoprior_20261208/ipd_mean.py comparison_geoprior/ipd_mean_train.pt
"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from core.data import get_data_module
DM = get_data_module(); DM.EMIT_IPD = True
from torch.utils.data import DataLoader
ld = DataLoader(DM.RotSet("train", "r8"), batch_size=16, shuffle=False, num_workers=6)
s = None; n = 0
for b in ld:
    x = b["ipd"].double(); s = x.sum(0) if s is None else s + x.sum(0); n += x.shape[0]
m = (s / n).float()
torch.save({"mean": m, "n": n, "split": "train", "mode": "r8", "ipd_scale": float(DM.IPD_SCALE)}, sys.argv[1])
print("n", n, "shape", tuple(m.shape), "mean abs", float(m.abs().mean()), "per-channel rms", [round(float(v), 4) for v in m.pow(2).mean((1, 2, 3)).sqrt()])
