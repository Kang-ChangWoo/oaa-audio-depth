#!/bin/bash
# devB stage-2 post-processing (DESIGN.md §3-4): per-image validation and test scores of best.pth (validation-selected),
# plus the decisive probe (correct / samescene / silence / poseperturb) on the test split.
#   post_stage2.sh /abs/path/to/run_dir            (run_dir holds best.pth + train_done.json)
set -euo pipefail
run=$1; here=$(cd "$(dirname "$0")/../.." && pwd); cd "$here"; source env.local.sh
export DATA_MODULE=${DATA_MODULE:-data_0422} AUG_CAPTURE=0 EVAL_BS=8 PYTHONDONTWRITEBYTECODE=1
# device: a FREE card locked in the shared n1 ledger under a non-runner prefix (so the queue runner treats it as busy), else CPU
LOCKDIR=/root/local1/changwoo/gpulock_n1; G=""
while :; do   # the scorers need CUDA (no CPU path): wait for a free card (GPU3 is reserved for evaluation)
for c in 3 0 1 2 4 5 6 7; do
  [[ -z $(nvidia-smi -i $c --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]] || continue
  # a stale runner lock naming a FINISHED run (its lane is gone, nothing will release it) may be taken over
  if [[ -f $LOCKDIR/$c ]]; then
    own=$(cut -d' ' -f1 "$LOCKDIR/$c"); [[ $own == n1-hera:* ]] || continue
    fr=${own#n1-hera:}; [[ -s $(dirname "$run")/$fr/train_done.json || -s $(dirname "$run")/$fr/ssl_done.json ]] || continue
    rm -f "$LOCKDIR/$c"
  fi
  ( set -o noclobber; printf 'post-n1-hera:%s %s\n' "$(basename "$run")" "$(date -u +%FT%TZ)" > "$LOCKDIR/$c" ) 2>/dev/null && { G=$c; break; }
done
[[ -n $G ]] && break; sleep 30
done
export CUDA_VISIBLE_DEVICES=$G; trap 'rm -f "$LOCKDIR/$G"' EXIT; echo "post on GPU$G $(date -u +%FT%TZ)"
[[ -s "$run/best.pth" ]] || { echo "no best.pth in $run" >&2; exit 1; }
PY=/opt/conda/envs/shared_audio/bin/python
$PY experiments/geoprior_20261208/score_perimage.py "$run" --ckpt best --split val  > "$run/post_val.log" 2>&1
$PY experiments/geoprior_20261208/score_perimage.py "$run" --ckpt best --split test > "$run/post_test.log" 2>&1
# unselected checkpoint too (A, conference 2026-12-09: best.pth is selected on the full val split, which exceeds the 10 % train budget)
[[ -s "$run/last.pth" ]] && $PY experiments/geoprior_20261208/score_perimage.py "$run" --ckpt last --split test > "$run/post_test_last.log" 2>&1 || true
$PY experiments/geoprior_20261208/decisive2_probe.py --run "$run" --ckpt best --out "$run/probe_test.json" > "$run/post_probe.log" 2>&1 || echo "probe failed (see post_probe.log)" >&2
echo "POST_DONE $run"; ls "$run" | grep -E "perimage|probe"
