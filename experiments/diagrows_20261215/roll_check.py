"""Exact heading-sign check (CPU): the depth panorama of step k+1 must equal that of step k rolled by a quarter turn.
Head front of step k+1 at azimuth s*90 deg in step k's panorama <-> depth[k+1] = roll(depth[k], -s*W/4)."""
import json, os, sys
from pathlib import Path
import numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = ""; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import data_0422 as R, data_mp3d as M
out = {}
for name, dm in (("replica", R), ("mp3d", M)):
    s = dm.RotSet("train", "r8").samples; have = set(s); pick = [x for x in s if x[1] % 4 < 3 and (x[0], x[1] + 1) in have]
    pick = [pick[i] for i in np.random.default_rng(0).choice(len(pick), 600, replace=False)]
    ld = (lambda sc, f: R._load_depth(f"{R.ROOT}/{sc}/erp_depth/erp_depth_{f:03d}.npy")) if name == "replica" else M._load_depth
    e = {1: [], -1: []}
    for sc, f in pick:
        a, ma = (t.numpy()[0] * 10 for t in ld(sc, f)); b, mb = (t.numpy()[0] * 10 for t in ld(sc, f + 1))
        for sg in (1, -1):
            q = np.roll(a, -sg * 128, -1); v = (np.roll(ma, -sg * 128, -1) > 0) & (mb > 0)
            if v.any(): e[sg].append(np.abs(q - b)[v].mean())
    out[name] = {"pairs": len(pick), "median_abs_diff_m": {"front turns toward +azimuth (model labels)": float(np.median(e[1])),
                 "front turns toward -azimuth (--yaw-flip)": float(np.median(e[-1]))}, "fraction_yaw_flip_closer": float(np.mean(np.array(e[-1]) < np.array(e[1])))}
(Path(__file__).resolve().parent / "results" / "roll_check.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out))
