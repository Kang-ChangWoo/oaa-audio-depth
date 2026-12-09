#!/bin/bash
# Per-image test + val scores of two finished runs (validation-selected best.pth) and their paired
# bootstrap CI (base = first run, treat = second). Eval only, a few minutes on one card.
# usage: bash hq_launch/score_pair.sh <gpu-index> <base-run-name> <treat-run-name>   -> hq_launch/logs/pair_<base>__<treat>.log
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
X=experiments/geoprior_20261208; C=comparison_geoprior; A="$2"; B="$3"
{
for r in $A $B; do
  [ -f $C/$r/train_done.json ] || { echo "[abort] $r has no train_done.json"; exit 1; }
  for sp in test val; do [ -f $C/$r/perimage_${sp}_best.json ] || EVAL_BS=${EVAL_BS:-8} $PY $X/score_perimage.py $C/$r --ckpt best --split $sp; done
  stat -c '%n %s' $C/$r/best.pth; md5sum $C/$r/best.pth
done
for sp in test val; do echo "== $sp: base $A vs treat $B"; $PY $X/paired_ci.py $C/$A/perimage_${sp}_best.json $C/$B/perimage_${sp}_best.json
  echo "== $sp, scenes resampled"; $PY $X/paired_ci.py $C/$A/perimage_${sp}_best.json $C/$B/perimage_${sp}_best.json --cluster scene; done
} > "hq_launch/logs/pair_${A}__${B}.log" 2>&1
