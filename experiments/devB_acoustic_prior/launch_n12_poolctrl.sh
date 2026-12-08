#!/bin/bash
# devB pool-size control (DESIGN.md §4 control 4), meant for n12 (Replica present locally, no MP3D): SSL B1 objective on
# Replica train echoes only (4 800 clips), 40 epochs = 192 k clip passes = the same exposure as the Replica+MP3D pilot.
# Usage on the node (after cloning the branch):  bash launch_n12_poolctrl.sh <card> [<repo_dir>] [<out_dir>]
#   git clone -b devB/acoustic-prior https://github.com/Kang-ChangWoo/oaa-audio-depth.git hear360_devB
set -euo pipefail
CARD=${1:?card}; REPO=${2:-$PWD}; OUT=${3:-/root/local1/changwoo/devB_acoustic_prior/runs}
export REPLICA_ROOT=${REPLICA_ROOT:-/root/local1/changwoo/replica_0422_lite}
export MP3D_ROOT=${MP3D_ROOT:-/nonexistent}      # not used by --sources replica (data_mp3d is imported but no MP3D file is read)
PY=${PY:-$(command -v python)}
cd "$REPO"; mkdir -p "$OUT"
# ledger lock (HQ 2026-12-08): n12 host /data2/changwoo/event/scale_ladder/repfree_event/queue/gpulock/<card>
LOCK=${GPULOCK_DIR:-/root/local1/changwoo/scale_ladder/repfree_event/queue/gpulock}/$CARD
if [[ -d $(dirname "$LOCK") ]]; then ( set -o noclobber; echo "n1-hera devB ssl_b1_replica_s0 $(date -u +%FT%TZ)" > "$LOCK" ) || { echo "card $CARD locked by someone else: $(cat "$LOCK")"; exit 1; }; fi
trap 'rm -f "$LOCK"' EXIT
export CUDA_VISIBLE_DEVICES=$CARD DATA_MODULE=data_0422 AUG_CAPTURE=0 OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1
$PY experiments/devB_acoustic_prior/ssl_pretrain.py --run-name ssl_b1_replica_s0 --out-dir "$OUT" --sources replica \
    --epochs 40 --batch-size 4 --accum 4 --lr 3e-4 --seed 0 --num-workers 6
