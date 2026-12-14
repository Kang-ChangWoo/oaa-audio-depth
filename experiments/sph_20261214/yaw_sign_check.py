"""Data-only check of the yaw sign of the 4 heading slots (no model, no depth prediction).
ILD of each slot (2-8 kHz echo energy, L minus R, dB) against a depth-derived left-minus-right nearness
for head front at ERP azimuth sigma * slot * 90 deg. sigma=+1: model POSES; sigma=-1: dataset (yaw-flip)."""
import os, sys, math, json
import numpy as np, torch
sys.path.insert(0, os.getcwd())
import data_0422 as dm
from model.oaa import _dir_pe
ds = dm.loader("train", 1, False, 0, "r8").dataset
rng = np.random.default_rng(0)
idx = rng.choice(len(ds), 400, replace=False)
H, W = 64, 128
d3 = _dir_pe(H, W, "cpu")[:, :3].numpy().reshape(H, W, 3)
wlat = np.cos((np.arange(H) + 0.5) / H * np.pi - np.pi / 2)[:, None]
ild = np.zeros((len(idx), 4)); side = np.zeros((len(idx), 4, 2))
for n, i in enumerate(idx):
    s = ds[int(i)]
    spec = s["spec"].numpy().astype(np.float64)                     # (8,256,512) rows = frequency
    e = (spec[:, 21:85, 16:] ** 2).sum((1, 2))                      # 2-8 kHz, skip the first columns (direct sound)
    ild[n] = 10 * np.log10(e[0::2] / e[1::2])                       # L over R per slot
    dep = torch.nn.functional.interpolate(s["depth"][None].float(), size=(H, W), mode="nearest")[0, 0].numpy()
    msk = torch.nn.functional.interpolate(s["mask"][None].float(), size=(H, W), mode="nearest")[0, 0].numpy() > 0
    near = np.where(msk, 1.0 / np.maximum(dep, 1e-3) ** 2, 0.0) * wlat
    for o in range(4):
        for j, sg in enumerate((+1, -1)):
            a = sg * o * math.pi / 2 - math.pi / 2                   # azimuth of the left-ear side
            u = np.array([math.sin(a), 0.0, math.cos(a)])
            side[n, o, j] = (near * (d3 @ u)).sum() / near.sum()
out = {"n": len(idx), "depth_scale_note": "depth units cancel in the normalised side index",
       "corr_ILD_vs_left_nearness": {f"slot{o}": {"model_POSES_sign": float(np.corrcoef(ild[:, o], side[:, o, 0])[0, 1]),
                                                   "dataset_sign_yaw_flip": float(np.corrcoef(ild[:, o], side[:, o, 1])[0, 1])} for o in range(4)}}
print(json.dumps(out, indent=1))
