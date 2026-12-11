#!/bin/bash
# Phase F: FULL-pair main setting, seed-matched deterministic pair (prereg: experiments/geoprior_20261208/README.md, "Phase F").
# Reference recipe of oaa_r8_fin (configs/replica/oaa_r8_fin.json): 40 epochs, warmup 8, bs 3 x accum 11, subset-aug, vdrop-kmax 4.
# usage: bash hq_launch/phaseF.sh <gpu-index> <ctrl|ctrlw4|dualw4|ipdwnw4|ipdw|ipdwn|ipd|ipdmean|dual|relpose|ipdz|dualz> [seed]
# ctrl = magnitude input (the reference input) | ipd = + inter-channel phase planes (--pair-feat ipd)
# ipdmean = heading-label control: same input layout as ipd, but every sample gets the SAME phase planes
#   (train-set mean per channel, comparison_geoprior/ipd_mean_train.pt from ipd_mean.py)
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
ARM="${2:?usage: phaseF.sh <gpu-index> <ctrl|ipd> [seed]}"; SEED="${3:-0}"
# dual = + short-window magnitude STFT plane (--pair-feat dualres: arrival-time resolution)
# relpose = magnitude input, inter-observation attention on relative pose only (--rel-pose-inter, relpose.py)
IPDM=comparison_geoprior/ipd_mean_train.pt
WU=8
# ctrlw4 = ctrl with warmup 4 (the setting under which a deterministic scratch reproduces the published 0.2368)
# ipdw = H-d: magnitude- and coherence-weighted phase planes, bilinear time resampling (data_0422 IPD_MODE=wcoh)
case "$ARM" in
  ctrl)
    EXTRA="" ;;
  ctrlw4)
    EXTRA=""; WU=4 ;;
  ipd)
    EXTRA="--pair-feat ipd" ;;
  ipdmean)
    [ -f $IPDM ] || { echo "missing $IPDM - run ipd_mean.py first"; exit 1; }
    EXTRA="--pair-feat ipd --ipd-const $IPDM" ;;
  ipdw)
    EXTRA="--pair-feat ipd"; export IPD_MODE=wcoh IPD_W_SCALE=1.6837 ;;
  ipdwn)
    # weighting only, nearest resize like the raw planes
    EXTRA="--pair-feat ipd"; export IPD_MODE=wcohn IPD_W_SCALE=1.6837 ;;
  ipdwnw4)
    EXTRA="--pair-feat ipd"; WU=4; export IPD_MODE=wcohn IPD_W_SCALE=1.6837 ;;
  ipdz)
    EXTRA="--pair-feat ipd --extra-plane-zero-init" ;;
  dual)
    EXTRA="--pair-feat dualres" ;;
  dualw4)
    EXTRA="--pair-feat dualres"; WU=4 ;;
  dualz)
    EXTRA="--pair-feat dualres --extra-plane-zero-init" ;;
  relpose)
    EXTRA="--rel-pose-inter" ;;
  *)
    echo "unknown arm $ARM"; exit 1 ;;
esac
RUN="geoF_${ARM}_det_s${SEED}"
exec $PY experiments/geoprior_20261208/train_geo.py \
  --run-name "$RUN" --nviews 8 --lr 5e-4 --warmup-ep $WU --epochs 40 --num-workers ${NW:-6} \
  --batch-size 3 --accum 11 --subset-aug --vdrop-kmax 4 \
  --seed "$SEED" --deterministic --seed-python-rng --out-dir comparison_geoprior $EXTRA \
  > "hq_launch/logs/${RUN}.log" 2>&1
