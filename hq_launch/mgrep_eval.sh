#!/bin/bash
# Turnkey eval + seed verdict for the mgrep seed-replication runs.
# PREREG (written 2026-12-06 18:0x KST, before any run finished):
#   Claims under test (from fixed-epoch s0 curve, perimage_all_transitions.json):
#     C1: m18 is the micgain optimum.
#     C2: 18->20 and 20->24 are real degradations (s0 paired CIs +0.0071, +0.0180).
#   Verdict rules on seed-mean fixed-epoch (ep40 last.pth) test MAE:
#     C1 Go   : mean(m18 seeds) < mean(m14 seeds) and < mean(m20 seeds), and every
#               individual m18 seed beats every individual m20/m24 seed.
#     C1 Pivot: orderings hold on means but seed ranges overlap -> report as
#               "m18 optimal in mean, overlap noted", move per-seed CIs to appendix.
#     C1 Kill : any other ordering of means -> the optimum claim is seed noise.
#     C2 Go   : m20 seed-mean > m18 seed-mean and m24 seed-mean > m20 seed-mean,
#               each gap > 0.005 (the campaign's practical-significance bar).
#     C2 Pivot: direction holds but a gap <= 0.005 -> degradation stated
#               directionally only.
#     C2 Kill : either direction reverses on seed means.
#   All seeds of every evaluated setting are reported; nothing dropped.
# usage: bash hq_launch/mgrep_eval.sh <gpu-index>   (needs the micgain NFS data: /root/storage/supple_mic_gain)
set -e
cd /root/storage/implementation/shared_audio/hear360
export CUDA_VISIBLE_DEVICES="${1:?usage: mgrep_eval.sh <gpu-index>}"
[ -d /root/storage/supple_mic_gain/apartment_0 ] || { echo "micgain data not on this node"; exit 1; }
export OMP_NUM_THREADS=4
RUNS=(0820_mgrep_m14_s1 0820_mgrep_m18_s1 0820_mgrep_m18_s2 0820_mgrep_m20_s1 0820_mgrep_m20_s2 0820_mgrep_m24_s1)
for r in "${RUNS[@]}"; do
  if [ ! -f comparison_0820/$r/train_done.json ]; then echo "NOT DONE: $r"; continue; fi
  if python -c "import json,sys; d=json.load(open('comparison_0820/micgain_eval_last/compare.json')); sys.exit(0 if '$r' in d else 1)" 2>/dev/null; then
    echo "already scored: $r"; continue
  fi
  echo "eval $r"
  DATA_MODULE=data_micgain STFT_HOP=44 EVAL_BS=8 \
    /opt/conda/bin/python eval.py --run-name $r --ckpt last \
    --out-dir comparison_0820 --compare-dir comparison_0820/micgain_eval_last
done
# Verdict table: seed means vs the s0 curve (0820_mg_ours_m{14,18,20,24} rows already in compare.json)
python - <<'PY'
import json
d = json.load(open('comparison_0820/micgain_eval_last/compare.json'))
def mae(k):
    v = d.get(k);
    return None if v is None else (v.get('MAE', v) if isinstance(v, dict) else v)
groups = {m: [f'0820_mg_ours_m{m}'] + [f'0820_mgrep_m{m}_s{s}' for s in (1,2)] for m in (14,18,20,24)}
means = {}
for m, ks in groups.items():
    vals = [(k, mae(k)) for k in ks if mae(k) is not None]
    means[m] = sum(v for _,v in vals)/len(vals)
    print(f"m{m}: " + ", ".join(f"{k.split('_')[-1] if 'mgrep' in k else 's0'}={v:.4f}" for k,v in vals) + f" | mean={means[m]:.4f}")
print(f"\nC1 (m18 optimum): m18 {means[18]:.4f} vs m14 {means[14]:.4f}, m20 {means[20]:.4f}")
print(f"C2 gaps: 18->20 {means[20]-means[18]:+.4f}, 20->24 {means[24]-means[20]:+.4f} (bar 0.005)")
PY
