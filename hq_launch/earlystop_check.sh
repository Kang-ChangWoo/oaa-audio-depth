#!/bin/bash
# Reports (does NOT kill) which runs meet the pre-registered early-stop rule
# (experiments/geoprior_20261208/README.md, amendment 4):
#   epoch >= 130 (warmup 80 + 50) AND the best val MAE improved by < 1% (relative) over the last
#   5 validation checks (50 epochs). best.pth is already saved at the best check, so stopping
#   changes no reported number. usage: bash hq_launch/earlystop_check.sh [log ...]
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- hq_launch/logs/geo[AD]_*_det_s*.log
for f in "$@"; do
  grep -oE "^\[ep [0-9]+\].*val_MAE=[0-9.]+" "$f" | sed -E 's/\[ep ([0-9]+)\].*val_MAE=([0-9.]+)/\1 \2/' | awk -v f="$(basename "$f" .log)" '
    { ep[NR]=$1; v[NR]=$2 }
    END { if (NR<6) { printf "%-34s checks=%d  KEEP (too few checks)\n", f, NR; exit }
          b=1e9; for(i=1;i<=NR;i++) if(v[i]<b) b=v[i];
          p=1e9; for(i=1;i<=NR-5;i++) if(v[i]<p) p=v[i];
          g=(p-b)/p; s=(ep[NR]+1>=130 && g<0.01) ? "STOP-ELIGIBLE" : "KEEP";
          printf "%-34s ep=%d best=%.4f best_5_checks_ago=%.4f gain=%.1f%%  %s\n", f, ep[NR]+1, b, p, 100*g, s }'
done
