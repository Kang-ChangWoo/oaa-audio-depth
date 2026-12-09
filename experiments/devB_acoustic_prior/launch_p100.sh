#!/bin/bash
# devB 100 %-pair main-line arm on a non-n1 node (HQ GPU grant 2026-12-09: n4 4/5, n11 0/2/3; HQ claims the card via hq-gpu).
# usage: bash launch_p100.sh <card> <arm> [out_dir]        arms: v2a_s1 | repv2a_s1 | b0v2a_s0 | mp3dv2a_s0
# Reference r8 recipe (40 ep, warmup 4, bs3 x accum11, deterministic) on ALL pairs, encoder path initialised from the SSL
# checkpoint (shared folder CKPT_DIR), encoder lr x1.0 (verdict 7). Writes <out_dir>/devB_<arm>_p100/ incl. per-image test/val
# scores and the decisive probe, so n1 can read the result over the shared folder. Set GPULOCK_DIR to also take a ledger lock.
set -euo pipefail
CARD=${1:?card}; ARM=${2:?arm}; OUT=${3:-/root/storage/implementation/shared_audio/hear360_devB_runs}
CKPT_DIR=${CKPT_DIR:-/root/storage/implementation/shared_audio/hear360_ckpt}
case $ARM in
  v2a_s1)     INIT=$CKPT_DIR/ssl_b1_s1_last.pth;          SEED=1 ;;
  repv2a_s1)  INIT=$CKPT_DIR/ssl_b1_replica_s1_last.pth;  SEED=1 ;;
  b0v2a_s0)   INIT=$CKPT_DIR/ssl_b0_s0_last.pth;          SEED=0 ;;
  mp3dv2a_s0) INIT=$CKPT_DIR/ssl_b1_mp3d_s0_last.pth;     SEED=0 ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
[ -f "$INIT" ] || { echo "missing SSL checkpoint $INIT"; exit 1; }
NAME=devB_${ARM}_p100
cd "$(dirname "$0")/../.."                                   # repo root of the devB/acoustic-prior checkout
if [ -d /root/local1/changwoo/replica_0422_lite/apartment_0/audio_wav ]; then export REPLICA_ROOT=/root/local1/changwoo/replica_0422_lite
else export REPLICA_ROOT=/root/storage/replica_0422; fi
for sc in room_2 apartment_1 office_4 office_3; do [ -d "$REPLICA_ROOT/$sc/erp_depth" ] || { echo "REPLICA_ROOT incomplete ($sc): $REPLICA_ROOT"; exit 1; }; done
export MP3D_ROOT=${MP3D_ROOT:-/nonexistent} R0422_SPLIT=off3 DATA_MODULE=data_0422 AUG_CAPTURE=0 OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=$CARD
PY=${PY:-$(command -v python)}
if [ -n "${GPULOCK_DIR:-}" ] && [ -d "$GPULOCK_DIR" ]; then
  ( set -o noclobber; echo "n1-hera devB $NAME $(date -u +%FT%TZ)" > "$GPULOCK_DIR/$CARD" ) || { echo "card $CARD locked: $(cat "$GPULOCK_DIR/$CARD")"; exit 1; }
  trap 'rm -f "$GPULOCK_DIR/$CARD"' EXIT
fi
mkdir -p "$OUT"
echo "[launch_p100] $NAME card $CARD host $(hostname) init $INIT replica $REPLICA_ROOT out $OUT sha $(git rev-parse --short HEAD)"
$PY train_oaa.py --nviews 8 --data-mode r8 --lr 5e-4 --warmup-ep 4 --epochs 40 --batch-size 3 --accum 11 --subset-aug --vdrop-kmax 4 \
    --val-every 1 --deterministic --seed-python-rng --seed $SEED --out-dir "$OUT" --init-encoder-only --enc-lr-mult 1.0 \
    --run-name $NAME --init "$INIT"
X=experiments/geoprior_20261208; RUN=$OUT/$NAME
EVAL_BS=8 $PY $X/score_perimage.py "$RUN" --ckpt best --split test
EVAL_BS=8 $PY $X/score_perimage.py "$RUN" --ckpt best --split val
EVAL_BS=8 $PY $X/score_perimage.py "$RUN" --ckpt last --split test
EVAL_BS=8 $PY $X/decisive2_probe.py --run "$RUN" --ckpt best --out "$RUN/probe_test.json"
echo "[launch_p100] done $NAME"
