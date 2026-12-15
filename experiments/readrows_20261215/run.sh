#!/usr/bin/env bash
# usage: run.sh <gpu>; needs CKPT_ROOT, MEANMAP_DIR, ROWS_OUT, MP3D_ROOT, REPLICA_ROOT, PY, PY_ECO in the environment
set -uo pipefail
cd "$(dirname "$0")/../.."; H=experiments/readrows_20261215
export CUDA_VISIBLE_DEVICES=$1 R0422_SPLIT=off3 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1; rc=0
O="oaa_r8_fin bat_r8_fin vit_r8_fin rn_r8_fin es_r8_fin"; t=$SECONDS
step() { "$@" || { echo "FAILED $? : $*"; rc=1; }; echo "elapsed $((SECONDS - t)) s"; }
step $PY $H/coarse_readout.py --data replica --split val --runs comparison_geoprior/geoF_ctrlw4_det_s0 $O
step $PY $H/coarse_readout.py --data replica --runs $O
DATA_MODULE=data_0422 step $PY $H/layout_prior_test.py
step $PY $H/coarse_readout.py --data mp3d --runs $O
step $PY_ECO $H/coarse_readout.py --data replica --split val --runs eco_r8_fin
step $PY_ECO $H/coarse_readout.py --data replica --runs eco_r8_fin
step $PY_ECO $H/coarse_readout.py --data mp3d --runs eco_r8
CUDA_VISIBLE_DEVICES="" step $PY $H/read_rows.py
echo "ROWS_EXIT $rc"
