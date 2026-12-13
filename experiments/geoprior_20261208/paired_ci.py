"""Paired per-image bootstrap CI between two runs' perimage_*.json (from score_perimage.py),
plus the preregistered Phase-A GO check.

  python experiments/geoprior_20261208/paired_ci.py BASE.json TREAT.json [--nboot 10000] [--seed 0]

Reports, for d_i = MAE_base_i - MAE_treat_i (positive = treatment better):
  mean d, 95% percentile CI, relative improvement (base - treat) / base,
  GO-bar check: relative >= 5% AND CI lower bound > 0  (README prereg, 창우 2026-12-08).
--cluster scene resamples whole SCENES instead of images (images of one scene are not independent).
With the 3 test scenes of off3 there are only 27 equally likely resamples, so that interval is
coarse; the per-scene differences are printed with it and are the thing to read.
Refuses unless both files score the same split and the same sample ids in the same order.
"""
import json, argparse, random


def _scene_groups(indices, differences, base, samples):
    groups = {}
    for i, diff, baseline in zip(indices, differences, base):
        groups.setdefault(samples[i][0], []).append((diff, baseline))
    return dict(sorted(groups.items()))


def per_scene_differences(A, B, samples):
    differences = [p - q for p, q in zip(A["per_image_mae_m"], B["per_image_mae_m"], strict=True)]
    groups = _scene_groups(A["idx"], differences, A["per_image_mae_m"], samples)
    return {s: {"n": len(g), "mean_diff_m": sum(v for v, _ in g) / len(g),
                "rel": sum(v for v, _ in g) / sum(b for _, b in g)} for s, g in groups.items()}


def compare(A, B, nboot=10000, seed=0, rel_bar=0.05, cluster="image", samples=None):
    assert A["split"] == B["split"], f"split mismatch {A['split']} vs {B['split']}"
    assert A["idx"] == B["idx"], "sample ids/order differ -- not a paired comparison"
    x, y = A["per_image_mae_m"], B["per_image_mae_m"]
    assert len(x) == len(y) == len(A["idx"]) > 0, "invalid per-image scores"
    n = len(x); d = [p - q for p, q in zip(x, y)]
    rng = random.Random(seed)
    per_scene = per_scene_differences(A, B, samples) if samples is not None else None
    if cluster == "scene":
        g = _scene_groups(A["idx"], d, x, samples)
        sc = list(g)

        def one():
            pick = [g[sc[rng.randrange(len(sc))]] for _ in sc]
            return sum(v for c in pick for v, _ in c) / sum(len(c) for c in pick)
        boots = sorted(one() for _ in range(nboot))
    else:
        boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(nboot))
    lo, hi = boots[int(0.025 * nboot)], boots[int(0.975 * nboot) - 1]
    mA, mB = sum(x) / n, sum(y) / n
    rel = (mA - mB) / mA
    return {"split": A["split"], "n": n,
           "base_mae_m": mA, "treat_mae_m": mB, "mean_diff_m": sum(d) / n,
           "cluster": cluster, "per_scene": per_scene, "ci95_m": [lo, hi],
           "rel_improvement": rel, "frac_images_treat_better": sum(v > 0 for v in d) / n,
           "go_bar": {"rel_ge": rel_bar, "rel_ok": rel >= rel_bar, "ci_lo_gt0": lo > 0,
                      "passed": (rel >= rel_bar) and (lo > 0)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("treat")
    ap.add_argument("--nboot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rel-bar", type=float, default=0.05)
    ap.add_argument("--cluster", default="image", choices=["image", "scene"])
    a = ap.parse_args()
    A, B = json.load(open(a.base)), json.load(open(a.treat))
    samples = None
    if a.cluster == "scene":
        import os, sys
        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, repo)
        os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from core.data import get_data_module
        samples = get_data_module()._Base(A["split"], "r8").samples
    res = compare(A, B, a.nboot, a.seed, a.rel_bar, a.cluster, samples)
    print(json.dumps({"base": a.base, "treat": a.treat, **res}, indent=1))


if __name__ == "__main__":
    main()
