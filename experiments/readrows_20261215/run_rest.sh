#!/usr/bin/env bash
# Row 7 cells that crashed in run.sh (EchoScan loader without idx; aug3dio missing for MP3D). Same environment as run.sh.
set -uo pipefail
cd "$(dirname "$0")/../.."; H=experiments/readrows_20261215; rc=0; t=$SECONDS
export CUDA_VISIBLE_DEVICES=$1 R0422_SPLIT=off3 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
step() { "$@" || { echo "FAILED $? : $*"; rc=1; }; echo "elapsed $((SECONDS - t)) s"; }
step $PY $H/coarse_readout.py --data replica --split val --runs es_r8_fin
step $PY $H/coarse_readout.py --data replica --runs es_r8_fin
step $PY $H/coarse_readout.py --data mp3d --runs oaa_r8_fin bat_r8_fin vit_r8_fin rn_r8_fin es_r8_fin
step $PY_ECO $H/coarse_readout.py --data mp3d --runs eco_r8
CUDA_VISIBLE_DEVICES="" step $PY $H/read_rows.py
echo "REST_EXIT $rc"
