#!/bin/bash
# Stage 1 geometry prior: depth autoencoder (experiments/geoprior_20261208/README.md prereg).
# usage: bash hq_launch/stage1.sh <gpu-index>        (~1-2 h on one card)
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
# latent masking: the 256x16x32 latent has as many numbers as the 256x512 depth map (ratio 1.0),
# so a plain AE converges to the identity (ae_val ~0.04-0.05 m). Masking 75% of latent positions
# (MAE-style, He et al. 2022) forces the decoder to COMPLETE geometry from partial structure,
# which is the prior stage 2 needs. Override: MASK_PCT=50 bash stage1.sh 3
MASK_PCT="${MASK_PCT:-75}"
exec $PY experiments/geoprior_20261208/stage1_depth_ae.py \
  --run-name geo_ae_m${MASK_PCT}_s0 --seed 0 --epochs 20 --batch-size 16 --mask-frac 0.${MASK_PCT} \
  --out-dir comparison_geoprior \
  > hq_launch/logs/stage1_geo_ae_m${MASK_PCT}_s0.log 2>&1
