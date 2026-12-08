#!/bin/bash
# Method D arms (prereg: experiments/geoprior_20261208/README.md, "D method V3").
# usage: bash hq_launch/phaseD.sh <gpu-index> <d|dshuf|dft|dscr> [seed]
# d     = range-support bottleneck, stage-1 ev_to_lat + decoder FROZEN (the method)
# dshuf = d with shuffled echo (control: what the frozen prior gives without the acoustics)
# dft   = same init, decoder fine-tuned (is freezing needed?)
# dscr  = same bottleneck, no stage-1 weights (is it the prior or the bottleneck?)
# Recipe identical to phaseA.sh (10% pairs, equal optimizer-step budget, deterministic).
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
ARM="${2:?usage: phaseD.sh <gpu-index> <d|dshuf|dft|dscr> [seed]}"; SEED="${3:-0}"
K="${K:-16}"; SPACING="${SPACING:-tof}"
GEO="comparison_geoprior/geo_sup_k${K}_${SPACING}_s0/geo_dec.pth"
case "$ARM" in
  d)     EXTRA="--geo-dec-init $GEO --geo-dec-freeze" ;;
  dshuf) EXTRA="--geo-dec-init $GEO --geo-dec-freeze --shuffled-echo" ;;
  dft)   EXTRA="--geo-dec-init $GEO" ;;
  dscr)  EXTRA="" ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
case "$ARM" in d|dshuf|dft) [ -f "$GEO" ] || { echo "missing $GEO - run stage1_sup.sh first"; exit 1; } ;; esac
RUN="geoD_${ARM}_k${K}${SPACING}_p01_det_s${SEED}"
exec $PY experiments/geoprior_20261208/train_geo.py \
  --run-name "$RUN" --nviews 8 --lr 5e-4 --warmup-ep 80 --epochs 400 --val-every 10 --num-workers ${NW:-6} \
  --batch-size 3 --accum 11 --subset-aug --vdrop-kmax 4 --range-evidence "$K" \
  --pair-frac 0.1 --seed "$SEED" --deterministic --seed-python-rng --out-dir comparison_geoprior $EXTRA \
  > "hq_launch/logs/${RUN}.log" 2>&1
