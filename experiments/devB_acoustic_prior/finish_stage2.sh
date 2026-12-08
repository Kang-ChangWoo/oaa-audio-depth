#!/bin/bash
# One-shot verdict for a finished stage-2 pair (DESIGN.md §5): paired per-image test CI (GO bar >= 5 %, CI > 0), the
# decisive probe summary of the treatment arm, and the per-image split (where does the prior help).
#   finish_stage2.sh <scratch_run_dir> <treat_run_dir>      (both must contain perimage_test_best.json from post_stage2.sh)
set -euo pipefail
S=$1; T=$2; here=$(cd "$(dirname "$0")/../.." && pwd); cd "$here"; source env.local.sh
export DATA_MODULE=data_0422 PYTHONDONTWRITEBYTECODE=1; PY=/opt/conda/envs/shared_audio/bin/python
pj() { ls "$1"/perimage_test*.json 2>/dev/null | head -1; }
BS=$(pj "$S"); BT=$(pj "$T"); [[ -s $BS && -s $BT ]] || { echo "missing per-image test json: S=$BS T=$BT" >&2; exit 1; }
echo "== paired CI (base = scratch $S, treat = $T)"; $PY experiments/geoprior_20261208/paired_ci.py "$BS" "$BT"
echo "== unselected last-checkpoint test (no val selection)"; LS=$(ls "$S"/perimage_test*last*.json 2>/dev/null | head -1); LT=$(ls "$T"/perimage_test*last*.json 2>/dev/null | head -1); [[ -s $LS && -s $LT ]] && $PY experiments/geoprior_20261208/paired_ci.py "$LS" "$LT" || echo "no last-ckpt per-image files"
echo "== validation (selection split, reference only)"; for d in "$S" "$T"; do v=$(ls "$d"/perimage_val*.json 2>/dev/null | head -1); [[ -s $v ]] && $PY -c "import json,sys;j=json.load(open('$v'));import statistics;print('$d', round(statistics.mean(j['per_image_mae_m']),4))"; done
echo "== decisive probe (treatment)"; [[ -s "$T/probe_test.json" ]] && $PY -c "import json;j=json.load(open('$T/probe_test.json'));print(json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in j.items()}, indent=1))" || echo "no probe json"
echo "== where does it help"; $PY experiments/devB_acoustic_prior/perimage_split.py "$BS" "$BT" --out "$T/perimage_split_vs_scratch.json"
