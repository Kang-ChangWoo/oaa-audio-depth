#!/bin/bash
# After Phase A (and a5 if present) finish: per-image test scores of the validation-selected
# best.pth, paired bootstrap CIs, and the echo-dependence probe. One card, ~15 min, eval only.
# usage: bash hq_launch/phaseA_post.sh <gpu-index>     -> hq_launch/logs/phaseA_post.log
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
X=experiments/geoprior_20261208; C=comparison_geoprior
{
RUNS=""
for a in a1 a2 a3 a4 a5; do
  r=$C/geoA_${a}_p01_det_s0
  [ -f $r/train_done.json ] && RUNS="$RUNS $r" || echo "[skip] $r has no train_done.json"
done
EVAL_BS=8 $PY $X/score_perimage.py $RUNS --ckpt best --split test
EVAL_BS=8 $PY $X/score_perimage.py $RUNS --ckpt best --split val
P() { [ -f $C/geoA_$1_p01_det_s0/perimage_test_best.json ] && [ -f $C/geoA_$2_p01_det_s0/perimage_test_best.json ] && \
      { echo "== base $1 vs treat $2"; $PY $X/paired_ci.py $C/geoA_$1_p01_det_s0/perimage_test_best.json $C/geoA_$2_p01_det_s0/perimage_test_best.json; }; }
P a1 a2; P a1 a3; P a3 a2; P a4 a3; P a5 a2; P a1 a5
W() { [ -f $C/geoA_$1_p01_det_s0/perimage_val_best.json ] && [ -f $C/geoA_$2_p01_det_s0/perimage_val_best.json ] && \
      { echo "== where (val): base $1 vs treat $2"; $PY $X/perimage_where.py $C/geoA_$1_p01_det_s0/perimage_val_best.json $C/geoA_$2_p01_det_s0/perimage_val_best.json; }; }
W a1 a2; W a3 a2; W a5 a2
for a in a1 a2; do
  echo "== probe $a"; EVAL_BS=8 $PY $X/decisive2_probe.py --run $C/geoA_${a}_p01_det_s0 --ckpt best --out $C/geoA_${a}_p01_det_s0/probe_test_best.json
done
for a in a1 a2 a3 a4 a5; do f=$C/geoA_${a}_p01_det_s0/best.pth; [ -f $f ] && { stat -c '%n %s' $f; md5sum $f; }; done
} > hq_launch/logs/phaseA_post.log 2>&1
