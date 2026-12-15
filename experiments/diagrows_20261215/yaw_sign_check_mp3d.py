"""Data-only yaw-sign check on MP3D, same statistic as experiments/sph_20261214/yaw_sign_check.py. CPU."""
import json, math, os, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); os.environ["CUDA_VISIBLE_DEVICES"] = ""
import data_mp3d as dm
from model.oaa import _dir_pe
ds = dm.RotSet("train", "r8"); idx = np.random.default_rng(0).choice(len(ds), 1200, replace=False)
H, W = 64, 128; d3 = _dir_pe(H, W, "cpu")[:, :3].numpy().reshape(H, W, 3)
wl = np.cos((np.arange(H) + .5) / H * np.pi - np.pi / 2)[:, None]
def one(i):
    s = ds[int(i)]; e = (s["spec"].numpy().astype(np.float64)[:, 21:85, 16:] ** 2).sum((1, 2)) + 1e-12
    f = lambda t: torch.nn.functional.interpolate(t[None].float(), size=(H, W), mode="nearest")[0, 0].numpy()
    near = np.where(f(s["mask"]) > 0, 1 / np.maximum(f(s["depth"]), 1e-3) ** 2, 0) * wl
    sd = [[(near * (d3 @ np.array([math.sin(a), 0, math.cos(a)]))).sum() / near.sum() for a in (g * o * math.pi / 2 - math.pi / 2 for g in (1, -1))] for o in range(4)]
    return 10 * np.log10(e[0::2] / e[1::2]), sd
torch.set_num_threads(1)
ok = [one(i) for i in idx]; ild = np.array([a for a, _ in ok]); sd = np.array([b for _, b in ok])
good = np.isfinite(sd).all((1, 2)) & np.isfinite(ild).all(1); c = lambda x, y: float(np.corrcoef(x[good], y[good])[0, 1])
out = {"n": int(good.sum()), "corr_ILD_vs_left_nearness": {f"slot{o}": {"model_POSES_sign": c(ild[:, o], sd[:, o, 0]), "dataset_sign_yaw_flip": c(ild[:, o], sd[:, o, 1])} for o in range(4)}}
(Path(__file__).resolve().parent / "results" / "yaw_sign_mp3d.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out))
