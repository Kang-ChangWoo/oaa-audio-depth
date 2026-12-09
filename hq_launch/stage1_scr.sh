#!/bin/bash
# Stage 1 control "scr": same depth autoencoder, data and budget as stage1.sh, but every training
# depth map has its 16x16 tiles randomly permuted (depth values and local surface kept, scene layout
# destroyed). Prereg: experiments/geoprior_20261208/README.md, "Control: is the gain geometric".
# usage: bash hq_launch/stage1_scr.sh <gpu-index>   -> comparison_geoprior/geo_ae_scr16_s0/geo_dec.pth
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
exec $PY experiments/geoprior_20261208/stage1_depth_ae.py \
  --run-name geo_ae_scr16_s0 --seed 0 --epochs 20 --batch-size 16 --mask-frac 0.75 --scramble-patch 16 \
  --out-dir comparison_geoprior \
  > hq_launch/logs/stage1_geo_ae_scr16_s0.log 2>&1
