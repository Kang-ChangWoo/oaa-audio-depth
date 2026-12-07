#!/bin/bash
# Stage 1 geometry prior: depth autoencoder (experiments/geoprior_20261208/README.md prereg).
# usage: bash hq_launch/stage1.sh <gpu-index>        (~1-2 h on one card)
source "$(dirname "$0")/_env_geoprior.sh" "$@" || exit 1
exec $PY experiments/geoprior_20261208/stage1_depth_ae.py \
  --run-name geo_ae_s0 --seed 0 --epochs 20 --batch-size 16 \
  --out-dir comparison_geoprior \
  > hq_launch/logs/stage1_geo_ae_s0.log 2>&1
