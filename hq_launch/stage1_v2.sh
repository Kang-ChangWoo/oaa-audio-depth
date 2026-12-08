#!/bin/bash
# Stage 1 V2: INPUT patch masking (standard MAE) -- latent masking (v1, geo_ae_m75_s0) reached
# ae_val 0.052 m ~ the unmasked identity AE 0.049 m, i.e. the encoder spread information redundantly
# across latent positions and the decoder never had to complete geometry.
# usage: bash hq_launch/stage1_v2.sh <gpu-index>   (MASK_PCT default 75; ~1 h on n11)
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
MASK_PCT="${MASK_PCT:-75}"
exec $PY experiments/geoprior_20261208/stage1_depth_ae.py \
  --run-name geo_ae_in${MASK_PCT}_s0 --seed 0 --epochs 20 --batch-size 16 --input-mask-frac 0.${MASK_PCT} \
  --out-dir comparison_geoprior \
  > hq_launch/logs/stage1_geo_ae_in${MASK_PCT}_s0.log 2>&1
