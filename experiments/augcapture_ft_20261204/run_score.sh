#!/bin/bash
# cycle-9 scoring: both checkpoints evaluated with AUG_CAPTURE unset (augmentation is train-time only)
cd /root/storage/implementation/shared_audio/hear360 && source env.local.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 DATA_MODULE=data_0422
PY=/opt/conda/envs/shared_audio/bin/python; S=experiments/simgap_oracle_20261203/simgap_oracle.py; OUT=/root/local1/changwoo/augcapture_ft_20261203/score
for c in clean sweep0.5ms sweep3ms floor30 floor20 tail6db eq3dio earmean; do
  for r in oaa_r8_augcap_ft_s0 oaa_r8_augcap_ctrl_ft_s0; do echo "/root/local1/changwoo/augcapture_ft_20261203/runs/rep/$r $c"; done
done | xargs -P 16 -L 1 bash -c ''"$PY"' '"$S"' --run $0 --cond $1 --every 10 --out '"$OUT"' > '"$OUT"'/logs/$(basename $0)__$1.log 2>&1; grep -h "MAE=" '"$OUT"'/logs/$(basename $0)__$1.log'
echo "### SCORE_DONE"
