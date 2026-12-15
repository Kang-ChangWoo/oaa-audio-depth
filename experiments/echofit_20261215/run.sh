#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ! $1 =~ ^[0-9]+$ ]]; then
    echo "usage: $0 <gpu>" >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
requested_out=${OUT_DIR:-}
source ./env.hb.sh
export OUT_DIR=${requested_out:-${OUT_DIR:?}}
: "${REPLICA_ROOT:?}" "${REF_CKPT:?}" "${PY:?}"
export CUDA_VISIBLE_DEVICES="$1" DATA_MODULE=data_0422 R0422_SPLIT=off3 SCORE_DEVICE=cuda
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

OUT_DIR=$(realpath -m "$OUT_DIR")
case "$OUT_DIR/" in
    "$(pwd -P)/"*) echo "OUT_DIR must be outside the checkout" >&2; exit 2 ;;
esac
stages=(predict train_S train_S-dirshuf train_C-gen fit score)
for path in "$OUT_DIR"/echofit_cache "$OUT_DIR"/results/{timing,e1_gates,e1_scores}.json; do
    if [[ -e $path || -L $path ]]; then
        echo "E1 output already exists: $path" >&2
        exit 1
    fi
done
for stage in "${stages[@]}"; do
    path="$OUT_DIR/logs/echofit_$stage.log"
    if [[ -e $path || -L $path ]]; then
        echo "E1 log already exists: $path" >&2
        exit 1
    fi
done
mkdir -p "$OUT_DIR/logs" "$OUT_DIR/results"
mkdir "$OUT_DIR/echofit_cache"
set -o noclobber

# Each timeout owns the entire stage process group, including data loader workers.
# Reserve two seconds for KILL escalation and the integer resolution of SECONDS.
begin=$SECONDS
elapsed_records=
run_stage() {
    local stage=$1 module=$2 rc=0 start=$SECONDS remaining temp
    shift 2
    remaining=$((1798 - (start - begin)))
    if ((remaining <= 0)); then
        rc=124
    else
        timeout --signal=TERM --kill-after=1s "${remaining}s" "$PY" -u \
            -m "experiments.echofit_20261215.$module" "$@" \
            > "$OUT_DIR/logs/echofit_$stage.log" 2>&1 || rc=$?
    fi
    elapsed_records+="${elapsed_records:+,}"$'\n'
    elapsed_records+="    \"$stage\": {\"seconds\": $((SECONDS - start)), \"exit_code\": $rc}"
    temp="$OUT_DIR/results/.echofit_timing.$$.tmp"
    printf '{\n  "budget_seconds": 1800,\n  "total_seconds": %d,\n  "stages": {%s\n  }\n}\n' \
        "$((SECONDS - begin))" "$elapsed_records" > "$temp"
    mv -f "$temp" "$OUT_DIR/results/timing.json"
    return "$rc"
}

run_stage predict predict
run_stage train_S train S
run_stage train_S-dirshuf train S-dirshuf
run_stage train_C-gen train C-gen
run_stage fit fit
run_stage score score
