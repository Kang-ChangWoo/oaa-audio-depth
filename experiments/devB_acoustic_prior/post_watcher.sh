#!/bin/bash
# Runs post_stage2.sh for every listed stage-2 run as soon as its train_done.json exists (used because the queue lanes that
# would have run POST were terminated on 2026-12-08 16:08 UTC while the trainings kept running). Sequential; the scorer
# itself waits for a free card. Stale runner locks on process-free cards for runs that have FINISHED are cleared first.
RUNS=/root/local1/changwoo/devB_acoustic_prior/runs; W=/root/local1/changwoo/hear360_devB; LOCKDIR=/root/local1/changwoo/gpulock_n1
LIST="devB_S_p10_s1 devB_S_p10_s0 devB_B1e1_p10_s0 devB_B1_p03_s0 devB_B1_p10_s0 devB_B0_p10_s0 devB_B2_p10_s0 devB_B1rep_p10_s0 devB_B1_p10_s1 devB_S_p03_s0"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
while :; do
  pending=0
  for r in $LIST; do
    [[ -s $RUNS/$r/train_done.json ]] || { pending=1; continue; }
    ls $RUNS/$r/perimage_test*best*.json >/dev/null 2>&1 && [[ -s $RUNS/$r/probe_test.json || -s $RUNS/$r/post_probe.log ]] && continue
    # clear stale runner locks of FINISHED runs on process-free cards (their lanes are gone, nothing will release them)
    for c in 0 1 2 3 4 5 6 7; do
      f=$LOCKDIR/$c; [[ -f $f ]] || continue
      owner=$(cut -d' ' -f1 "$f"); [[ $owner == n1-hera:* ]] || continue
      run=${owner#n1-hera:}; [[ -s $RUNS/$run/train_done.json ]] || continue
      [[ -z $(nvidia-smi -i $c --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]] && { rm -f "$f"; log "cleared stale lock GPU$c ($run finished)"; }
    done
    log "post $r"; bash $W/experiments/devB_acoustic_prior/post_stage2.sh $RUNS/$r > $RUNS/$r/post_driver.log 2>&1; log "post $r rc=$? $(tail -1 $RUNS/$r/post_driver.log)"
  done
  [[ $pending -eq 0 ]] && { log "all done"; break; }
  sleep 120
done
