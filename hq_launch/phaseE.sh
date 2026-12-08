#!/bin/bash
# Phase E: pair-budget sweep of the Phase A finding (prereg: experiments/geoprior_20261208/README.md,
# "Phase E"). Same recipe as phaseA.sh; only the pair fraction changes, with epochs / warmup /
# val interval scaled by 1/fraction so every budget sees the same number of training samples
# (40 full-data epochs) and has the same 40 validation checks.
# usage: bash hq_launch/phaseE.sh <gpu-index> <a1|a2> <pct: 1|5> [seed]
# a1 = scratch decoder | a2 = geo-dec frozen (same stage-1 weights as Phase A)
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
ARM="${2:?usage: phaseE.sh <gpu-index> <a1|a2> <pct> [seed]}"; PCT="${3:?pct 1 or 5}"; SEED="${4:-0}"
GEO="comparison_geoprior/geo_ae_m${MASK_PCT:-75}_s0/geo_dec.pth"
case "$PCT" in 1|2|5) ;; *) echo "pct must be 1, 2 or 5"; exit 1 ;; esac
EXTRA=""
case "$ARM" in
  a1) ;;
  a2) [ -f "$GEO" ] || { echo "missing $GEO"; exit 1; }; EXTRA="--geo-dec-init $GEO --geo-dec-freeze" ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
EP=$((4000 / PCT)); WU=$((800 / PCT)); VE=$((100 / PCT))
RUN="geoE_${ARM}_p$(printf '%03d' "$PCT")_det_s${SEED}"
exec $PY experiments/geoprior_20261208/train_geo.py \
  --run-name "$RUN" --nviews 8 --lr 5e-4 --warmup-ep $WU --epochs $EP --val-every $VE --num-workers ${NW:-6} \
  --batch-size 3 --accum 11 --subset-aug --vdrop-kmax 4 \
  --pair-frac 0.0$PCT --seed "$SEED" --deterministic --seed-python-rng --out-dir comparison_geoprior $EXTRA \
  > "hq_launch/logs/${RUN}.log" 2>&1
