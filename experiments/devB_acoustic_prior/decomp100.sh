#!/bin/bash
# Angular-scale error decomposition (A's err_scale_decomp.py, eval only) for every 100 %-pair run that has a per-image test
# score but no decomposition yet, plus the three references. Writes <run>/decomp_{test,val}_best.json. Needs one card
# (CUDA_VISIBLE_DEVICES set by the queue runner). usage: bash decomp100.sh [runs_dir]
set -u
R=${1:-/root/local1/changwoo/devB_acoustic_prior/runs}; cd "$(dirname "$0")/../.." && source env.local.sh
export DATA_MODULE=data_0422; PY=/opt/conda/envs/shared_audio/bin/python
for d in $R/ref_oaa_r8_fin $R/ref_oaa_r8_ctrl40_s1 $R/ref_oaa_r8_ctrl40_s2 $R/devB_*_p100_s*; do
  [ -f $d/perimage_test_best.json ] || continue
  for sp in test val; do
    [ -f $d/decomp_${sp}_best.json ] && continue
    $PY experiments/geoprior_20261208/err_scale_decomp.py $d --split $sp --ckpt best --out $d/decomp_${sp}_best.json > /dev/null && echo "decomp $(basename $d) $sp ok"
  done
done
