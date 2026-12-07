#!/bin/bash
# Phase A feasibility arm (prereg: experiments/geoprior_20261208/README.md).
# usage: bash hq_launch/phaseA.sh <gpu-index> <a1|a2|a3|a4> [seed]      (~2-3 h per arm)
# a1 = scratch decoder | a2 = geo-dec frozen | a3 = geo-dec fine-tuned | a4 = a3 + shuffled echo
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
ARM="${2:?usage: phaseA.sh <gpu-index> <a1|a2|a3|a4> [seed]}"; SEED="${3:-0}"
GEO="comparison_geoprior/geo_ae_s0/geo_dec.pth"
EXTRA=""
case "$ARM" in
  a1) ;;
  a2) EXTRA="--geo-dec-init $GEO --geo-dec-freeze" ;;
  a3) EXTRA="--geo-dec-init $GEO" ;;
  a4) EXTRA="--geo-dec-init $GEO --shuffled-echo" ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
case "$ARM" in a2|a3|a4) [ -f "$GEO" ] || { echo "missing $GEO - run stage1.sh first"; exit 1; } ;; esac
RUN="geoA_${ARM}_p01_s${SEED}"
exec $PY experiments/geoprior_20261208/train_geo.py \
  --run-name "$RUN" --nviews 8 --lr 5e-4 --warmup-ep 4 --epochs 40 \
  --batch-size 3 --accum 11 --subset-aug --vdrop-kmax 4 \
  --pair-frac 0.1 --seed "$SEED" --out-dir comparison_geoprior $EXTRA \
  > "hq_launch/logs/${RUN}.log" 2>&1
