#!/usr/bin/env python3
"""Where does an arm help? Paired per-image deltas (base - treat) from two `score_perimage.py` outputs, split by scene and by
ground-truth depth statistics of each test item (NEXT_TARGET step 3: find the condition in which the acoustic prior helps,
then maximise there).

  DATA_MODULE=data_0422 python experiments/devB_acoustic_prior/perimage_split.py BASE.json TREAT.json [--out split.json]

Output (printed + json): per scene: n, mean delta, 95 % bootstrap CI, fraction of images improved; per quartile of mean GT depth
and of the fraction of near pixels (< 1.5 m): the same. Positive delta = treatment better. Reads only the depth files of the
test split (no model); refuses unpaired inputs like paired_ci.py.
"""
import os, sys, json, argparse
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
os.environ.setdefault("DATA_MODULE", "data_0422")
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("treat"); ap.add_argument("--out", default="")
ap.add_argument("--nboot", type=int, default=5000); ap.add_argument("--seed", type=int, default=0); A = ap.parse_args()
B, T = json.load(open(A.base)), json.load(open(A.treat))
assert B["split"] == T["split"] and B["idx"] == T["idx"], "not a paired comparison (split or sample order differs)"
d = np.array(B["per_image_mae_m"]) - np.array(T["per_image_mae_m"]); idx = list(B["idx"])
from core.data import get_data_module
DM = get_data_module(); ds = DM.RotSet(B["split"], "r8")
scene, mean_depth, near_frac = [], [], []
for i in idx:
    sc, front = ds.samples[int(i)]
    dep, m = ds._depth(sc, front); dep = dep[0].numpy() * DM.MAX_DEPTH; m = m[0].numpy() > 0
    scene.append(sc); mean_depth.append(float(dep[m].mean())); near_frac.append(float((dep[m] < 1.5).mean()))
scene = np.array(scene); mean_depth = np.array(mean_depth); near_frac = np.array(near_frac)
rng = np.random.RandomState(A.seed)
def summ(mask):
    x = d[mask]; n = len(x)
    if n == 0: return None
    bs = [rng.choice(x, n, replace=True).mean() for _ in range(A.nboot)]
    return dict(n=int(n), mean_delta=float(x.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                frac_improved=float((x > 0).mean()), base_mae=float(np.array(B["per_image_mae_m"])[mask].mean()), treat_mae=float(np.array(T["per_image_mae_m"])[mask].mean()))
out = {"split": B["split"], "n": len(d), "overall": summ(np.ones(len(d), bool)), "by_scene": {}, "by_mean_depth_quartile": {}, "by_near_fraction_quartile": {}}
for sc in sorted(set(scene)): out["by_scene"][sc] = summ(scene == sc)
for name, v in (("by_mean_depth_quartile", mean_depth), ("by_near_fraction_quartile", near_frac)):
    q = np.quantile(v, [0.25, 0.5, 0.75])
    bins = np.digitize(v, q)
    for b in range(4):
        lo = float(v[bins == b].min()) if (bins == b).any() else None; hi = float(v[bins == b].max()) if (bins == b).any() else None
        out[name][f"Q{b+1}"] = dict(range=[lo, hi], **(summ(bins == b) or {}))
def row(k, s): return f"{k:28s} n={s['n']:4d}  base {s['base_mae']:.4f}  treat {s['treat_mae']:.4f}  delta {s['mean_delta']:+.4f} [{s['ci95'][0]:+.4f},{s['ci95'][1]:+.4f}]  improved {s['frac_improved']:.2f}"
print(row("overall", out["overall"]))
for k, s in out["by_scene"].items(): print(row(f"scene {k}", s))
for name in ("by_mean_depth_quartile", "by_near_fraction_quartile"):
    for k, s in out[name].items(): print(row(f"{name[3:]} {k} {s['range'][0]:.2f}-{s['range'][1]:.2f}", s))
if A.out: json.dump(out, open(A.out, "w"), indent=1); print("wrote", A.out)
