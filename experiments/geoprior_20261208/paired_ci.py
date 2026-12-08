"""Paired per-image bootstrap CI between two runs' perimage_*.json (from score_perimage.py),
plus the preregistered Phase-A GO check.

  python experiments/geoprior_20261208/paired_ci.py BASE.json TREAT.json [--nboot 10000] [--seed 0]

Reports, for d_i = MAE_base_i - MAE_treat_i (positive = treatment better):
  mean d, 95% percentile CI, relative improvement (base - treat) / base,
  GO-bar check: relative >= 5% AND CI lower bound > 0  (README prereg, 창우 2026-12-08).
Refuses unless both files score the same split and the same sample ids in the same order.
"""
import json, argparse, random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("treat")
    ap.add_argument("--nboot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rel-bar", type=float, default=0.05)
    a = ap.parse_args()
    A, B = json.load(open(a.base)), json.load(open(a.treat))
    assert A["split"] == B["split"], f"split mismatch {A['split']} vs {B['split']}"
    assert A["idx"] == B["idx"], "sample ids/order differ -- not a paired comparison"
    x, y = A["per_image_mae_m"], B["per_image_mae_m"]
    n = len(x); d = [p - q for p, q in zip(x, y)]
    rng = random.Random(a.seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(a.nboot))
    lo, hi = boots[int(0.025 * a.nboot)], boots[int(0.975 * a.nboot) - 1]
    mA, mB = sum(x) / n, sum(y) / n
    rel = (mA - mB) / mA
    res = {"base": a.base, "treat": a.treat, "split": A["split"], "n": n,
           "base_mae_m": mA, "treat_mae_m": mB, "mean_diff_m": sum(d) / n,
           "ci95_m": [lo, hi], "rel_improvement": rel, "frac_images_treat_better": sum(v > 0 for v in d) / n,
           "go_bar": {"rel_ge": a.rel_bar, "rel_ok": rel >= a.rel_bar, "ci_lo_gt0": lo > 0,
                      "passed": (rel >= a.rel_bar) and (lo > 0)}}
    print(json.dumps({k: v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
