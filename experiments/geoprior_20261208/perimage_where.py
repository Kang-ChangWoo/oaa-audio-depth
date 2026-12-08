"""Where does the treatment help? Paired per-image differences (base - treat, positive = treat
better) from two perimage_*.json files, split by scene and by quartile of the image's GT mean
depth. CPU, reads depth maps only.
  DATA_MODULE=data_0422 python experiments/geoprior_20261208/perimage_where.py BASE.json TREAT.json
"""
import os, sys, json
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
os.environ.setdefault("DATA_MODULE", "data_0422")
import numpy as np
from core.data import get_data_module
from core.metrics import cos_lat

A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert A["split"] == B["split"] and A["idx"] == B["idx"]
DM = get_data_module(); ds = DM._Base(A["split"], "r8")
x, y = np.array(A["per_image_mae_m"]), np.array(B["per_image_mae_m"]); d = x - y
wl = cos_lat(256, "cpu").view(1, 256, 1)
scene, gmean = [], []
for i in A["idx"]:
    sc, fr = ds.samples[i]; dep, m = ds._depth(sc, fr); w = wl * m
    scene.append(sc); gmean.append(float((dep * w).sum() / w.sum().clamp_min(1e-6)) * 10.0)
scene, gmean = np.array(scene), np.array(gmean)


def row(name, k):
    print(f"{name:24s} n={k.sum():4d} base={x[k].mean():.4f} treat={y[k].mean():.4f} "
          f"diff={d[k].mean():+.4f} rel={d[k].mean()/x[k].mean()*100:+.1f}% treat_better={np.mean(d[k]>0)*100:.0f}%")


row("all", np.ones(len(d), bool))
for s in sorted(set(scene)): row(s, scene == s)
qs = np.quantile(gmean, [0.25, 0.5, 0.75]); b = np.digitize(gmean, qs)
for q in range(4): row(f"GT mean depth Q{q+1} ({gmean[b==q].min():.2f}-{gmean[b==q].max():.2f} m)", b == q)
print("corr(per-image diff, base error) =", round(float(np.corrcoef(d, x)[0, 1]), 3))
