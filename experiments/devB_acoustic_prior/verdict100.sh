#!/bin/bash
# 100 %-pair verdict table (CPU): every finished devB_*_p100_* arm vs the three references (paper ckpt = selected seed,
# matched 40-ep scratch seeds 1/2), paired per-image bootstrap CI on TEST (best.pth), plus the probe summary.
# Writes results/stage2/verdict_100pct.json. usage: bash verdict100.sh
set -u
R=/root/local1/changwoo/devB_acoustic_prior/runs; cd "$(dirname "$0")/../.." && source env.local.sh
export DATA_MODULE=data_0422 CUDA_VISIBLE_DEVICES=""; PY=/opt/conda/envs/shared_audio/bin/python
O=experiments/devB_acoustic_prior/results/stage2; mkdir -p $O; TMP=$(mktemp -d)
printf '%-26s %8s  %-28s %-28s %-28s  %s\n' arm test_best "vs paper 0.2368" "vs ctrl40_s1 0.2691" "vs ctrl40_s2 0.2792" "probe samescene/silence"
for d in $R/devB_*_p100_s*; do
  n=$(basename $d); [ -f $d/perimage_test_best.json ] || continue
  row="$n"; mae=$($PY -c "import json,numpy as np;print(f\"{np.mean(json.load(open('$d/perimage_test_best.json'))['per_image_mae_m']):.4f}\")")
  row="$row $mae"
  for ref in ref_oaa_r8_fin ref_oaa_r8_ctrl40_s1 ref_oaa_r8_ctrl40_s2; do
    $PY experiments/geoprior_20261208/paired_ci.py $R/$ref/perimage_test_best.json $d/perimage_test_best.json > $TMP/${n}__${ref}.json 2>/dev/null
    row="$row $($PY -c "import json;d=json.load(open('$TMP/${n}__${ref}.json'));print(f\"{100*d['rel_improvement']:+.1f}% [{100*d['ci95_m'][0]/d['base_mae_m']:+.1f},{100*d['ci95_m'][1]/d['base_mae_m']:+.1f}]\")")"
  done
  if [ -f $d/probe_test.json ]; then row="$row $($PY -c "import json;c=json.load(open('$d/probe_test.json'))['conditions'];print(f\"{c['samescene']['mae_m']:.3f}/{c['silence']['mae_m']:.3f}\")")"; fi
  echo "$row"
done | tee $O/verdict_100pct.txt
$PY - "$TMP" "$O/verdict_100pct.json" <<'PY'
import json,sys,glob,os
out={}
for f in sorted(glob.glob(sys.argv[1]+"/*.json")):
    n,ref=os.path.basename(f)[:-5].split("__"); d=json.load(open(f))
    out.setdefault(n,{})[ref]={k:d[k] for k in ("base_mae_m","treat_mae_m","mean_diff_m","ci95_m","rel_improvement","frac_images_treat_better")}
json.dump(out,open(sys.argv[2],"w"),indent=1)
PY
rm -rf $TMP
