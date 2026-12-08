#!/bin/bash
# Stage 1 for method D: range-support -> depth decoder, depth maps only
# (experiments/geoprior_20261208/README.md, "D method V3").
# usage: bash hq_launch/stage1_sup.sh <gpu-index>      (~1 h on one card)
# env: K (default 16), SPACING (tof|log, default tof), KIND (hist|onset, default hist)
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
K="${K:-16}"; SPACING="${SPACING:-tof}"; KIND="${KIND:-hist}"
RUN="geo_sup_k${K}_${SPACING}_s0"; [ "$KIND" = hist ] || RUN="geo_sup_${KIND}_k${K}_${SPACING}_s0"
exec $PY experiments/geoprior_20261208/stage1_support_dec.py \
  --run-name "$RUN" --K "$K" --spacing "$SPACING" --kind "$KIND" --seed 0 --epochs 20 --batch-size 16 \
  --out-dir comparison_geoprior > "hq_launch/logs/stage1_${RUN}.log" 2>&1
