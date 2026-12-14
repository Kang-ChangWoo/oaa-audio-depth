#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || ! $1 =~ ^([0-9]+|cpu)$ ]]; then
    echo "usage: $0 <gpu|cpu> <armA> <armB> | --gate-only | --time-scoring <G-run> <F-run>" >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
source ./env.hb.sh
: "${OUT_DIR:?}" "${REPLICA_ROOT:?}" "${REF_CKPT:?}" "${PY:?}"
if [[ $1 == cpu ]]; then
    export CUDA_VISIBLE_DEVICES="" SCORE_DEVICE=cpu
else
    export CUDA_VISIBLE_DEVICES="$1" SCORE_DEVICE=cuda
fi
export DATA_MODULE=data_0422 R0422_SPLIT=off3
shift
exec "$PY" -u -m experiments.sphfield_20261214.score_readout "$@"
