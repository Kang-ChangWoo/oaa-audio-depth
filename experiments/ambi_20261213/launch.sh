#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: $0 <gpu-index|cpu> <sbin8|ssyn8|amb0|amb1|amb3|amb5|amb5h> [seed]" >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
source ./env.hb.sh
: "${OUT_DIR:?set OUT_DIR in env.hb.sh}" "${REPLICA_ROOT:?set REPLICA_ROOT in env.hb.sh}"
export CUDA_VISIBLE_DEVICES="$1" R0422_SPLIT=off3 ENC_CHUNK=16 OMP_NUM_THREADS=4
device=()
if [[ $1 == cpu ]]; then
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
    device=(--device cpu)
fi
unset AMBI_ALLOW_PLACEHOLDER TRAIN_FP32 STFT_WINDOW STFT_NFFT STFT_WIN STFT_HOP
unset AUGMENT_3DIO AUG_CAPTURE AUG_PAIRED EXC_NORM DROP_DIRECT DIRECT_GAIN_DB SPEC_LOG1P EAR_MEAN

arm=$2 seed=${3:-0}
case "$arm" in
    sbin8)
        export DATA_MODULE=data_0422
        input=(--nviews 8 --pair-feat stackall) ;;
    ssyn8)
        : "${AMBI_CACHE:?set AMBI_CACHE in env.hb.sh}"
        export DATA_MODULE=data_ssyn
        input=(--nviews 8 --pair-feat stackall) ;;
    amb0|amb1|amb3|amb5|amb5h)
        : "${AMBI_CACHE:?set AMBI_CACHE in env.hb.sh}"
        export DATA_MODULE=data_ambi AMBI_ORDER="${arm:3:1}" AMBI_HORIZ=0
        planes=$(( (AMBI_ORDER + 1) ** 2 ))
        if [[ $arm == amb5h ]]; then export AMBI_HORIZ=1; planes=11; fi
        input=(--stack-planes "$planes" --data-mode "$arm") ;;
    *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
if [[ $seed != 0 && ( $seed != 1 || ( $arm != sbin8 && $arm != amb5 && $arm != ssyn8 ) ) ]]; then
    echo "the registered recipe allows seed 0, and seed 1 only for the sbin8/amb5 follow-up and the amb5/ssyn8 pair (Amendment 5)" >&2
    exit 2
fi

run="ambi_${arm}_det_s${seed}"
if [[ -e $OUT_DIR/$run || -L $OUT_DIR/$run ]]; then
    echo "run directory already exists: $OUT_DIR/$run" >&2
    exit 1
fi
if [[ ! -s experiments/ambi_20261213/convention.json ]]; then
    echo "X1 must freeze convention.json before X2/X3 starts" >&2
    exit 1
fi

"${PY:-python}" - <<'PY'
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import data_0422

module = os.environ["DATA_MODULE"]
if module == "data_ssyn":
    from data_ssyn import scene_cache
    from experiments.ambi_20261213.build_cache import file_md5

    root = Path(os.environ["AMBI_CACHE"])
    gate_path = Path("experiments/ambi_20261213/results/ssyn_gate.json")
    if not gate_path.is_file():
        raise SystemExit("ssyn8 requires a passing Amendment 4 gate")
    gate = json.loads(gate_path.read_text())
    manifest_bytes = (root / "ssyn8_manifest.json").read_bytes()
    if not gate["passed"] or gate["cache_manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest():
        raise SystemExit("ssyn8 requires a passing Amendment 4 gate for the current cache")
    manifest = json.loads(manifest_bytes)

for split, expected in (("train", 12), ("val", 3), ("test", 3)):
    scenes = Counter(scene for scene, _ in data_0422._index(split))
    if len(scenes) != expected or any(n != 400 for n in scenes.values()):
        raise SystemExit(f"incomplete Replica off3 {split}: {dict(scenes)}")
    if module == "data_ambi":
        for scene in scenes:
            for suffix in ("ambi5", "depth"):
                path = Path(os.environ["AMBI_CACHE"]) / f"{scene}_{suffix}.npy"
                if not path.is_file():
                    raise SystemExit(f"missing Ambisonic cache: {path}")
    if module == "data_ssyn":
        for scene, count in scenes.items():
            path = root / f"{scene}_ssyn8.npy"
            scene_cache(root, scene, count)
            if file_md5(path) != manifest["scenes"][scene]["md5"]:
                raise SystemExit(f"synthesis cache checksum mismatch: {path}")
PY

mkdir -p "$OUT_DIR/logs"
mkdir "$OUT_DIR/$run"  # atomic reservation, including concurrent launches of the same arm/seed
exec "${PY:-python}" -u train_oaa.py "${device[@]}" "${input[@]}" --run-name "$run" --out-dir "$OUT_DIR" \
    --seed "$seed" --deterministic --seed-python-rng --epochs 40 --warmup-ep 4 --lr 5e-4 \
    --batch-size 3 --accum 11 --num-workers "${NW:-6}" > "$OUT_DIR/logs/$run.log" 2>&1
