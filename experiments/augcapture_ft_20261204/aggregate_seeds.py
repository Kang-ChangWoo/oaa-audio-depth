#!/usr/bin/env python3
"""Cycle-16 seed aggregation: AUG_CAPTURE fine-tune (A) vs matched control (B) on the yaw-stratified 120-sample subset.

Reads <score_root>/<run>/<run>__<cond>.json (simgap_oracle.py output) for every run given on the command line and
<baseline>/oaa_r8_fin__{clean,prior,<cond>}.json for the paper checkpoint and the train-mean prior on the SAME subset.
Prints MAE and f = (MAE - clean_paper) / (prior - clean_paper) per run, then mean +- sd per family (A / B), the
difference B - A with the pooled seed sd, and the pre-registered A gate:
  clean(A) <= clean(B) + 0.005  AND  A < B on sweep0.5ms, floor30, tail6db  AND  mean(B - A) > sd across seeds.
  python3 aggregate_seeds.py --score-root <dir> --baseline <dir> --A oaa_r8_augcap_ft_s0 ... --B oaa_r8_augcap_ctrl_ft_s0 ...
"""
import argparse, json, os, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--score-root", required=True); ap.add_argument("--baseline", required=True)
ap.add_argument("--A", nargs="+", required=True); ap.add_argument("--B", nargs="+", required=True)
ap.add_argument("--conds", nargs="+", default=["clean", "sweep0.5ms", "sweep3ms", "floor30", "floor20", "tail6db", "tail12db", "eq3dio", "earmean"])
ap.add_argument("--ckpt", default="last", help="last (fine-tunes, PREREG-16) | best; selects the <run>__<cond>[__last].json files")
ap.add_argument("--paper-run", default="oaa_r8_fin", help="basename of the frozen reference checkpoint in --baseline (oaa_r8_fin | bat_r8_fin)")
ap.add_argument("--val", action="store_true", help="read the runs' validation-manifest scores from <score_root>/<run>/val/ (baseline dir must hold the val-manifest paper/prior jsons)")
ap.add_argument("--json-out"); A = ap.parse_args()
SUF = "" if A.ckpt == "best" else f"__{A.ckpt}"
def load(path):
    with open(path) as fh: return json.load(fh)
prior = load(os.path.join(A.baseline, f"{A.paper_run}__prior.json"))["MAE"]
paper = {c: load(os.path.join(A.baseline, f"{A.paper_run}__{c}.json")) for c in A.conds}
subset = paper["clean"].get("subset"); clean_paper = paper["clean"]["MAE"]
# every baseline file must come from the same manifest as the clean file (guards against a stray every-10 json in the dir)
for c, j in paper.items(): assert j["n"] == paper["clean"]["n"] and j.get("subset") == subset, ("baseline", c, j["n"], j.get("subset"), subset)
_pr = load(os.path.join(A.baseline, f"{A.paper_run}__prior.json")); assert _pr["n"] == paper["clean"]["n"] and _pr.get("subset") == subset, ("baseline prior", _pr["n"], _pr.get("subset"))
assert subset is not None, "baseline jsons were produced with --every, not --subset"
def table(runs):
    out = {}
    for r in runs:
        row = {}
        for c in A.conds:
            fp = os.path.join(A.score_root, r, "val" if A.val else "", f"{r}__{c}{SUF}.json")
            if not os.path.isfile(fp): row[c] = np.nan; continue
            j = load(fp); assert j["n"] == paper["clean"]["n"] and j.get("subset") == subset, (fp, j["n"], j.get("subset"), subset)
            row[c] = j["MAE"]
        out[r] = row
    return out
TA, TB = table(A.A), table(A.B)
f = lambda m: (m - clean_paper) / (prior - clean_paper)
print(f"subset={subset} n={paper['clean']['n']}  paper clean={clean_paper:.4f}  prior={prior:.4f}")
print(f"{'run':28s}" + "".join(f"{c:>12s}" for c in A.conds))
print(f"{'paper ckpt':28s}" + "".join(f"{paper[c]['MAE']:12.4f}" for c in A.conds))
print(f"{'paper f':28s}" + "".join(f"{f(paper[c]['MAE']):12.2f}" for c in A.conds))
for name, T in (("A (AUG_CAPTURE)", TA), ("B (control)", TB)):
    for r, row in T.items(): print(f"{r:28s}" + "".join(f"{row[c]:12.4f}" for c in A.conds))
    M = np.array([[row[c] for c in A.conds] for row in T.values()], float)
    sd = np.nanstd(M, 0, ddof=1) if len(T) > 1 else np.full(len(A.conds), np.nan)
    print(f"{name + ' mean':28s}" + "".join(f"{v:12.4f}" for v in np.nanmean(M, 0)))
    print(f"{name + ' sd':28s}" + "".join(f"{v:12.4f}" for v in sd))
    print(f"{name + ' f':28s}" + "".join(f"{f(v):12.2f}" for v in np.nanmean(M, 0)))
MA = np.array([[row[c] for c in A.conds] for row in TA.values()], float); MB = np.array([[row[c] for c in A.conds] for row in TB.values()], float)
nA, nB = int((~np.isnan(MA[:, 0])).sum()), int((~np.isnan(MB[:, 0])).sum())
diff = np.nanmean(MB, 0) - np.nanmean(MA, 0)
sd_pool = np.sqrt((np.nanvar(MA, 0, ddof=1) if nA > 1 else 0) + (np.nanvar(MB, 0, ddof=1) if nB > 1 else 0))
print(f"{'B - A':28s}" + "".join(f"{v:12.4f}" for v in diff)); print(f"{'seed sd (pooled)':28s}" + "".join(f"{v:12.4f}" for v in sd_pool))
ci = {c: i for i, c in enumerate(A.conds)}
gate_clean = bool(np.nanmean(MA[:, ci["clean"]]) <= np.nanmean(MB[:, ci["clean"]]) + 0.005)
gate_cond = all(diff[ci[c]] > 0 for c in ("sweep0.5ms", "floor30", "tail6db"))
gate_sd = all(diff[ci[c]] > sd_pool[ci[c]] for c in ("sweep0.5ms", "floor30", "tail6db")) if (nA > 1 and nB > 1) else False
passed = gate_clean and gate_cond and gate_sd and nA >= 3 and nB >= 3
print(f"\nA gate: seeds A={nA} B={nB}; clean ok={gate_clean}; A<B on sweep0.5ms/floor30/tail6db={gate_cond}; diff>sd={gate_sd} -> {'PASS' if passed else 'not (yet) passed'}")
if A.json_out:
    json.dump(dict(subset=subset, prior=prior, paper={c: paper[c]["MAE"] for c in A.conds}, A=TA, B=TB, diff=dict(zip(A.conds, diff.tolist())),
                   sd_pool=dict(zip(A.conds, sd_pool.tolist())), gate=dict(clean=gate_clean, cond=bool(gate_cond), sd=bool(gate_sd), nA=nA, nB=nB, passed=bool(passed))),
              open(A.json_out, "w"), indent=1)
