# devB runs — cost and provenance log (DESIGN.md §7c)

| run | arm | git SHA | recipe | steps | GPU / wall | status |
|---|---|---|---|---|---|---|
| ssl_b1_s0 | M1 SSL B1 (T1+T2+T3, pose queries) | 27e5cad | pool Replica+MP3D train (33 600 clips), 6 ep, bs 4 x accum 4, lr 3e-4, bf16 | 12 600 | 1x3090, ~18 GB | running (launched 2026-12-08) |
| ssl_b0_s0 | M1 SSL B0 (T2 only, no pose query) | 27e5cad | same | 12 600 | 1x3090, ~18 GB | running |
| devB_S_p10_s0 | M2 S scratch @10 % | 27e5cad | --pair-frac 0.1 (perm seed 12345), 400 ep, bs 3 x accum 11, lr 5e-4, warmup 40 ep, --deterministic --seed-python-rng, val every 10 ep | 6 000 (ref 5 840) | 1x3090 | queued |

Step accounting: 10 % = 480 items / 33 per optimizer step = 15 steps per epoch (drop_last) -> 400 ep = 6 000 steps; the 100 % reference is 146 x 40 = 5 840. Warm-up 40 ep = 600 steps vs the reference 4 ep = 584 steps.

Clarification of the §7c "25 % pilot" (2026-12-08, before any stage-2 B result): all stage-2 arms run the full 400-epoch
schedule so the cosine horizon matches S; the pre-registered early stop is read at epoch 100 (= 25 % of the steps) by
comparing the arm's validation MAE with S's validation MAE at the same epoch (both under the 400-epoch schedule). If a B arm
is not better than S on validation at epoch 100, that arm is stopped (PIVOT) and the remaining 75 % is not spent.
Post-processing of every finished arm: `post_stage2.sh <run_dir>` (val + test per-image scores of best.pth, decisive probe).
