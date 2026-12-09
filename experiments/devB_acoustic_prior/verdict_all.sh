#!/bin/bash
# Main verdict driver: for every finished SSL arm at 10 % pairs, paired per-image test CI vs BOTH scratch seeds (best and
# unselected last checkpoint), probe summary, per-image split vs scratch seed 0. Prints a compact table + writes
# results/stage2/verdict_10pct.json on the branch.  Usage: bash verdict_all.sh
set -u
W=$(cd "$(dirname "$0")/../.." && pwd); R=/root/local1/changwoo/devB_acoustic_prior/runs; cd "$W"; source env.local.sh
export DATA_MODULE=data_0422 PYTHONDONTWRITEBYTECODE=1; PY=/opt/conda/envs/shared_audio/bin/python
ARMS="devB_B1e1_p10_s0 devB_B1_p10_s0 devB_B0_p10_s0 devB_B2_p10_s0 devB_B1rep_p10_s0 devB_B1_p10_s1 devB_B2_p10_s1 devB_B1v2a_p10_s0 devB_B1pose_p10_s0 devB_B1timescr_p10_s0 devB_B1rep_p10_s1 devB_B1mp3d_p10_s0"
OUT=experiments/devB_acoustic_prior/results/stage2/verdict_10pct.json
$PY - "$R" "$OUT" $ARMS <<'PY'
import json, sys, os, subprocess, statistics
R, OUT, *ARMS = sys.argv[1:]
def pj(run, ck): 
    p=f"{R}/{run}/perimage_test_{ck}.json"; return p if os.path.exists(p) else None
def ci(base, treat):
    r=subprocess.run(["/opt/conda/envs/shared_audio/bin/python","experiments/geoprior_20261208/paired_ci.py",base,treat],capture_output=True,text=True)
    try: return json.loads(r.stdout[r.stdout.index("{"):])
    except Exception: return {"error": r.stdout[-300:]+r.stderr[-300:]}
out={}
for arm in ARMS:
    if not pj(arm,"best"): continue
    e={"probe": {k:v["mae_m"] for k,v in json.load(open(f"{R}/{arm}/probe_test.json"))["conditions"].items()} if os.path.exists(f"{R}/{arm}/probe_test.json") else None}
    for s in ("devB_S_p10_s0","devB_S_p10_s1"):
        for ck in ("best","last"):
            b,t=pj(s,ck),pj(arm,ck)
            if b and t:
                c=ci(b,t); e[f"vs_{s[-2:]}_{ck}"]={k:c.get(k) for k in ("base_mae_m","treat_mae_m","mean_diff_m","ci95_m","rel_improvement","frac_images_treat_better")} if "error" not in c else c
    out[arm]=e
json.dump(out, open(OUT,"w"), indent=1)
print(f"{'arm':22s} {'test(best)':>10s} {'vs S0 rel [CI]':>26s} {'vs S1 rel':>10s} {'same-scene':>10s} {'silence':>8s}")
for arm,e in out.items():
    v=e.get("vs_s0_best",{}); v1=e.get("vs_s1_best",{}); pr=e.get("probe") or {}
    if "treat_mae_m" in v:
        lo=v["mean_diff_m"]-v["ci95_m"][0]; 
        print(f"{arm:22s} {v['treat_mae_m']:10.4f} {100*v['rel_improvement']:+6.1f}% [{100*v['ci95_m'][0]/v['base_mae_m']:+5.1f},{100*v['ci95_m'][1]/v['base_mae_m']:+5.1f}] {100*v1.get('rel_improvement',float('nan')):+9.1f}% {pr.get('samescene',float('nan')):10.3f} {pr.get('silence',float('nan')):8.3f}")
PY
echo "wrote $OUT"
