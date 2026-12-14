#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 || ! $1 =~ ^[0-9]+$ || ! $3 =~ ^[1-9][0-9]*$ ]]; then
    echo "usage: $0 <gpu> <G|F|Ftshuf|Fbrand|Fphys> <epochs>" >&2
    exit 2
fi
case "$2" in
    G|F|Ftshuf|Fbrand|Fphys) ;;
    *) echo "unknown arm: $2" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
source ./env.hb.sh
: "${OUT_DIR:?}" "${REPLICA_ROOT:?}" "${REF_CKPT:?}" "${PY:?}"
export CUDA_VISIBLE_DEVICES="$1" DATA_MODULE=data_0422 R0422_SPLIT=off3
run="sphT1_${2}_s0"
if [[ -e $OUT_DIR/$run || -L $OUT_DIR/$run ]]; then
    echo "run directory already exists: $OUT_DIR/$run" >&2
    exit 1
fi
mkdir -p "$OUT_DIR/logs"
set -o noclobber
exec "$PY" -u -m experiments.sphfield_20261214.train_readout --arm "$2" --epochs "$3" \
    > "$OUT_DIR/logs/$run.log" 2>&1
