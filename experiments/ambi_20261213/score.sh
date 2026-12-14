#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "usage: $0 <gpu-index|cpu> <runA> <runB>" >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
source ./env.hb.sh
: "${OUT_DIR:?set OUT_DIR in env.hb.sh}" "${REPLICA_ROOT:?set REPLICA_ROOT in env.hb.sh}"
export CUDA_VISIBLE_DEVICES="$1" R0422_SPLIT=off3
if [[ $1 == cpu ]]; then
    export CUDA_VISIBLE_DEVICES="" SCORE_DEVICE=cpu
fi
unset AMBI_ALLOW_PLACEHOLDER STFT_WINDOW STFT_NFFT STFT_WIN STFT_HOP
unset AUGMENT_3DIO AUG_CAPTURE AUG_PAIRED EXC_NORM DROP_DIRECT DIRECT_GAIN_DB SPEC_LOG1P EAR_MEAN
exec "${PY:-python}" -u experiments/ambi_20261213/score_pair.py "$2" "$3"
