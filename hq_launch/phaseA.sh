#!/bin/bash
# Phase A feasibility arm (prereg: experiments/geoprior_20261208/README.md).
# usage: bash hq_launch/phaseA.sh <gpu-index> <a1|a2|a3|a4|a5> [seed]      (~2-3 h per arm)
# a1 = scratch decoder | a2 = geo-dec frozen | a3 = geo-dec fine-tuned | a4 = a3 + shuffled echo
# a5 = decoder frozen at RANDOM init (control for a2: pretrained content vs merely not training the decoder)
source "$(dirname "$0")/_env_geoprior.sh" "$1" || exit 1
ARM="${2:?usage: phaseA.sh <gpu-index> <a1|a2|a3|a4> [seed]}"; SEED="${3:-0}"
# J2 (A x B): ENC_INIT=<path to B's SSL checkpoint> [ENC_LR_MULT=0.1] TAG=ssl adds encoder-only init
# (B's flags: --init <ckpt> --init-encoder-only --enc-lr-mult), e.g. ENC_INIT=.../ssl_b1_s0/last.pth TAG=ssl ... a2 0
# GEO_RUN=<stage-1 run> TAG=<suffix> selects another stage 1 (e.g. GEO_RUN=geo_ae_in75_s0 TAG=in75);
# the default is the Phase A stage 1 and an empty tag, so the original run names are unchanged.
GEO="comparison_geoprior/${GEO_RUN:-geo_ae_m${MASK_PCT:-75}_s0}/geo_dec.pth"
EXTRA=""
case "$ARM" in
  a1) ;;
  a2) EXTRA="--geo-dec-init $GEO --geo-dec-freeze" ;;
  a3) EXTRA="--geo-dec-init $GEO" ;;
  a4) EXTRA="--geo-dec-init $GEO --shuffled-echo" ;;
  a5) EXTRA="--geo-dec-freeze-random" ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
case "$ARM" in a2|a3|a4) [ -f "$GEO" ] || { echo "missing $GEO - run stage1.sh first"; exit 1; } ;; esac
RUN="geoA_${ARM}${TAG:-}_p01_det_s${SEED}"
# pair-frac 0.1 has 10x fewer optimizer steps per epoch, so the step budget is equalised to the
# full-data 40-ep recipe by 10x the epochs (same LR schedule shape, same total steps ~5800).
# warmup 80 = 10x the reference oaa_r8_fin warmup_ep 8 (configs/replica/oaa_r8_fin.json).
# --val-every 10: 40 val checks over the run = the reference's 40 (val 1200 >> train 480 at 10%).
# --deterministic + --seed-python-rng: node/run nondeterminism measured at 9.26% (detcheck
# 2026-10-18) exceeds the 5% GO bar; Python random drives --subset-aug and is otherwise unseeded.
# NW=<workers> env raises DataLoader workers if the node's CPUs allow (default 6 = reference).
exec $PY experiments/geoprior_20261208/train_geo.py \
  --run-name "$RUN" --nviews 8 --lr 5e-4 --warmup-ep 80 --epochs 400 --val-every 10 --num-workers ${NW:-6} \
  --batch-size 3 --accum 11 --subset-aug --vdrop-kmax 4 \
  ${ENC_INIT:+--init $ENC_INIT --init-encoder-only --enc-lr-mult ${ENC_LR_MULT:-0.1}} \
  --pair-frac 0.1 --seed "$SEED" --deterministic --seed-python-rng --out-dir comparison_geoprior $EXTRA \
  > "hq_launch/logs/${RUN}.log" 2>&1
