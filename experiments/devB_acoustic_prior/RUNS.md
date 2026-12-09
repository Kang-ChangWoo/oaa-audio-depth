# devB runs — cost and provenance log (DESIGN.md §7c)

| run | arm | git SHA | recipe | steps | GPU / wall | status |
|---|---|---|---|---|---|---|
| ssl_b1_s0 | M1 SSL B1 (T1+T2+T3, pose queries) | 27e5cad | pool Replica+MP3D train (33 600 clips), 6 ep, bs 4 x accum 4, lr 3e-4, bf16 | 12 600 | 1x3090, ~18 GB | running (launched 2026-12-08) |
| ssl_b0_s0 | M1 SSL B0 (T2 only, no pose query) | 27e5cad | same | 12 600 | 1x3090, ~18 GB | running |
| devB_S_p10_s0 | M2 S scratch @10 %, seed 0 | 27e5cad | --pair-frac 0.1 (perm seed 12345), 400 ep, bs 3 x accum 11, lr 5e-4, warmup 40 ep, --deterministic --seed-python-rng, val every 10 ep | 6 000 (ref 5 840) | 1x3090 (GPU1) | running (2026-12-08 07:47 UTC; ep 10 val 3.23 m, warm-up) |
| ssl_b1_s1 | M1 SSL B1 seed 1 | 364fa0b | same as ssl_b1_s0, --seed 1 | 12 600 | 1x3090 (GPU2) | running (2026-12-08 07:47 UTC) |
| devB_S_p10_s1 | M2 S scratch @10 %, seed 1 | 364fa0b | same as S s0, --seed 1 | 6 000 | 1x3090 (GPU6) | running (07:47 UTC) |
| devB_B1_p10_s0 | M2 B1: SSL(B1) init, encoder lr x 0.1 | 364fa0b | S recipe + --init ssl_b1_s0/last.pth --init-encoder-only --enc-lr-mult 0.1; POST post_stage2.sh | 6 000 | 1x3090 | queued (guard: ssl_b1_s0/ssl_done.json) |
| devB_B1e1_p10_s0 | SSL-exposure point: B1 from the epoch-1 SSL checkpoint (ep00.pth) | ccf4f15 | S recipe + --init ssl_b1_s0/ep00.pth --init-encoder-only --enc-lr-mult 0.1; POST post_stage2.sh | 6 000 | 1x3090 | queued (guard: ep00.pth; DESIGN §7c early read, seed 0 only) |
| devB_B0_p10_s0 | M2 B0: SSL(B0 plain MAE) init | 364fa0b | S recipe + --init ssl_b0_s0/last.pth --init-encoder-only --enc-lr-mult 0.1 | 6 000 | 1x3090 | queued (guard: ssl_b0_s0) |
| devB_B2_p10_s0 | M2 B2: SSL(B1) init, encoder frozen 50 % then lr x 0.1 | 364fa0b | S recipe + --init ssl_b1_s0/last.pth --init-encoder-only --enc-lr-mult 0.1 --freeze-enc-frac 0.5 | 6 000 | 1x3090 | queued (guard: ssl_b1_s0) |

Step accounting: 10 % = 480 items / 33 per optimizer step = 15 steps per epoch (drop_last) -> 400 ep = 6 000 steps; the 100 % reference is 146 x 40 = 5 840. Warm-up 40 ep = 600 steps vs the reference 4 ep = 584 steps.

Clarification of the §7c "25 % pilot" (2026-12-08, before any stage-2 B result): all stage-2 arms run the full 400-epoch
schedule so the cosine horizon matches S; the pre-registered early stop is read at epoch 100 (= 25 % of the steps) by
comparing the arm's validation MAE with S's validation MAE at the same epoch (both under the 400-epoch schedule). If a B arm
is not better than S on validation at epoch 100, that arm is stopped (PIVOT) and the remaining 75 % is not spent.
Post-processing of every finished arm: `post_stage2.sh <run_dir>` (val + test per-image scores of best.pth, decisive probe).
| devB_B1_p10_s1 | M2 B1 seed 1 | f5da809 | S recipe (--seed 1) + --init ssl_b1_s1/last.pth --init-encoder-only --enc-lr-mult 0.1 | 6 000 | 1x3090 | queued (guard: ssl_b1_s1) |
| devB_B2_p10_s1 | M2 B2 seed 1 | f5da809 | as B1 s1 + --freeze-enc-frac 0.5 | 6 000 | 1x3090 | queued (guard: ssl_b1_s1) |
| ssl_b1_replica_s0 | control 4: pool size (Replica-only SSL, 40 ep = equal exposure) | f5da809 | n1 queue (GPU5), same recipe as launch_n12_poolctrl.sh | 12 000 | 1x3090 (n1) | queued 2026-12-08 ~09:50 UTC |
| ssl_b1_poseshuf_s0 | control 2: pose-shuffled SSL (B1 objective, poses permuted per sample) | 744a87c | pooled, 6 ep, same recipe as ssl_b1_s0 + --pose-shuffle | 12 600 | 1x3090 | queued (after the stage-2 seed arms) |
| devB_S_p03_s0 | budget curve: scratch @3 % pairs (144 items) | 075dfad | --pair-frac 0.03, 1200 ep x 5 steps = 6000 (equal steps), warmup 120 ep, val every 30 | 6 000 | 1x3090 | queued (end of queue; justified by the positive epoch-100 early read) |
| devB_B1_p03_s0 | budget curve: B1 (6-ep SSL encoder) @3 % pairs | 075dfad | as S p03 + --init ssl_b1_s0/last.pth --init-encoder-only --enc-lr-mult 0.1 | 6 000 | 1x3090 | queued (guard: ssl_b1_s0) |
| devB_B1rep_p10_s0 | control 4 stage 2: B1 from the Replica-only SSL encoder @10 % | 387b384 | S recipe + --init ssl_b1_replica_s0/last.pth --init-encoder-only --enc-lr-mult 0.1 | 6 000 | 1x3090 | queued (guard: ssl_b1_replica_s0) |
| devB_B1v2a_p03_s0 | V2a @3 %: SSL(B1) init, encoder lr x 1.0 | b0c18c8 | as B1 p03 but --enc-lr-mult 1.0; post inside the command | 6 000 | 1x3090 | queued (head) |
| devB_B1v2a_p10_s0 | V2a @10 %: SSL(B1 6-ep) init, encoder lr x 1.0 | 65da618 | S recipe + --init ssl_b1_s0/last.pth --init-encoder-only --enc-lr-mult 1.0; post in-command | 6 000 | 1x3090 | queued (night mode) |
| devB_S_p30_s0 | budget curve: scratch @30 % (1 440 items) | 65da618 | --pair-frac 0.3, 133 ep x 44 steps = 5 852 (equal steps), warmup 13 ep, val every 3 | 5 852 | 1x3090 | queued |
| devB_B1_p30_s0 | budget curve: B1 (6-ep encoder, lr x0.1) @30 % | 65da618 | as S p30 + encoder-only init | 5 852 | 1x3090 | queued |
| ssl_b1_timescr_s0 | control 3: time-scrambled SSL (B1 objective, STFT frames shuffled) | 65da618 | pooled, 6 ep, same recipe as ssl_b1_s0 + --time-scramble | 12 600 | 1x3090 | queued |
| geoA_a2ssl_p01_det_s0 | A x B combined arm (A's a2: frozen depth-pretrained decoder) + B's SSL encoder init, A's harness | main cec82a4 | `ENC_INIT=hear360_ckpt/ssl_b1_s0_last.pth TAG=ssl hq_launch/phaseA.sh <card> a2 0` (enc lr x0.1), 10 % pairs, A's recipe; read vs A's a2 (0.3024) and a1 (0.3149) per-image test with paired CI | A's budget (400 ep) | 1x3090 (n1 GPU7) | running since 2026-12-08 21:44 UTC; init verified: decoder 82 tensors from geo_ae_m75_s0/geo_dec.pth (frozen), encoder path 125 tensors from the SSL checkpoint, deterministic |

SSL epoch-1 stop rule (read at step 1000 of 2100, per-window means recovered from the cumulative log): B1 s0 T1 0.233, B1 s1 0.235 vs copy/pool-mean baseline 0.356 -> rule met, pretraining continues to 6 epochs. B0 (T1 not optimised) 0.67. T3 fell 2.4 -> 0.92 (sum of three z-scored L1 terms).

Invalid/aborted entries (HQ rule 13: never delete, record with reason):
- 2026-12-08 09:17 UTC `devB_B1_p10_s0` lane dispatched on GPU5 while its guard (ssl_b1_s0/ssl_done.json) was still unmet, so it would have held an idle card for ~5 h; the idle lane was killed before any training step (no checkpoint, no result) and the line re-queued. The runner now skips guarded lines until their file exists (`runner.sh` dispatch patch).
- 2026-12-08 `score_best` first two launches of the 40-ep best.pth re-scoring produced no output: (1) nested quoting dropped the `$R` variable, (2) the worktree lacked the untracked `cw_realdata/*.npy|npz|json` reference files (copied from the main checkout). Third launch valid.

Early read (2026-12-08T11:04Z, pre-registered at 25 % of the steps): devB_B1e1_p10_s0 val MAE 0.6226 m at epoch 100 vs scratch S s0 0.7407 / s1 0.7139 at epoch 100 -> the arm continues (rule: stop only if not better than S). Train loss 0.0196 vs 0.045 / 0.028.

SSL completion (2026-12-08T14:20Z): ssl_b1_s0 final-epoch T1 0.0954 / T3 0.429; ssl_b1_s1 T1 0.0991; ssl_b0_s0 T2 0.0227 (T1 unoptimised 0.732); 12 600 steps, ~6.5 h each; checkpoints (bytes, md5) in `results/ssl_final.json`.
Stage-2 launches 14:19 UTC: devB_B1_p03_s0 (GPU0), devB_B1_p10_s0 (GPU2), devB_B0_p10_s0 (GPU4), all with encoder-only init confirmed (125 tensors).
- Invalid entry: 14:18:34 UTC a dispatch trace run by hand (debugging a suspected stall that was only the 5-min poll) dequeued devB_B1_p03_s0 and logged a launch on GPU4, but the lane failed to start (`setsid: failed to execute .../bash`); nothing ran; the line was re-queued and launched normally at 14:19:06 on GPU0. The stray RUNNING/DONE rows for GPU4 14:18:34 are void.
- Invalid entry: 2026-12-08 16:06 UTC post-processing of devB_S_p10_s1 / s0 fell back to CPU (free cards still carried stale runner locks) and failed immediately (`score_perimage.py` needs CUDA: "No CUDA GPUs are available"); no files written. post_stage2.sh now waits for a free card (GPU3 reserved for evaluation) and has no CPU path; the two scratch arms are re-scored after the early SSL arm frees GPU3.
- Operational incident (2026-12-08 16:08 UTC, recorded as required): while stopping the failed CPU post driver I killed every process whose command line matched `post_stage2.sh`; that matched the eight queue LANE wrappers (their argument string carries the POST command), not only the driver. The eight trainings themselves (separate python processes) were unaffected and continue (log ages < 70 s at 16:11, all cards occupied as before), but their lanes' automatic POST and FINISHED bookkeeping are lost. Replacement: `post_watcher.sh` (background) runs `post_stage2.sh` for each run when its `train_done.json` appears and clears the stale ledger locks of finished runs. Cause: pattern kill instead of PID-by-PID; rule re-affirmed.

PIVOT (2026-12-08T16:18Z, pre-registered 25 % read for the 3 % arm = epoch 300 of 1200): devB_B1_p03_s0 val 0.779 (flattening: 0.796 / 0.787 / 0.779 at epochs 240 / 270 / 300) vs scratch devB_S_p03_s0 0.519 at epoch 300 -> stopped (not better than S). Failure signature = "B1 not better than S while the SSL losses are healthy" (DESIGN §7d row 1): encoder lr x 0.1 may pin the pretrained features at 144 pairs. V2a = same arm with encoder lr x 1.0, queued at the head. The 10 % arms show the opposite ordering at matched epoch 90 (B1 0.667 < B0 0.704 < S 0.762 / 0.774), so the 3 % behaviour is budget-specific.

Stage-2 completions (training-log validation is pixel-pooled; the table metric comes from `score_perimage`):
| devB_S_p10_s0 | finished 2026-12-08T17:17Z | best val (pooled) 0.3654 | last-epoch val 0.3793 (ep 400) | test per-image: pending post |
| devB_S_p10_s1 | finished 2026-12-08T17:17Z | best val (pooled) 0.6030 | last-epoch val 0.6037 (ep 400) | test per-image: pending post |
| devB_B1e1_p10_s0 | finished 2026-12-08T17:17Z | best val (pooled) 0.3633 | last-epoch val 0.3717 (ep 400) | test per-image: pending post |

## Verdict 1 (2026-12-08T17:39Z) — B1e1 (epoch-1 SSL encoder, enc lr x 0.1) vs scratch at 10 % pairs, per-image TEST (n = 1200), `results/stage2/`
| comparison | base MAE | treat MAE | paired diff [95 % CI] | relative | images better | GO (>= 5 %, CI > 0) |
|---|---|---|---|---|---|---|
| vs scratch seed 0 (best.pth) | 0.3599 | 0.3478 | +0.0121 [+0.0057, +0.0183] | 3.4 % | 56 % | no (CI > 0, below 5 %) |
| vs scratch seed 0 (last.pth, unselected) | 0.3604 | 0.3488 | +0.0116 [+0.0052, +0.0182] | 3.2 % | 57 % | no |
| vs scratch seed 1 (best.pth) | 0.5981 | 0.3478 | +0.2502 [+0.2391, +0.2616] | 41.8 % | 93 % | yes (but seed 1 is a failed scratch seed) |
Decisive probe (test, best.pth): correct / same-scene swap / silence / pose +15 deg = scratch s0 0.360 / 0.922 / 0.934 / 0.387; B1e1 0.348 / 0.960 / 0.782 / 0.386 -> both arms collapse without their own echo (mean map 0.751), so the gain is acoustic, not a room prior.
Where it helps (vs scratch s0, per-image split): frl_apartment_5 +0.056 [+0.042, +0.070] (69 % better), apartment_2 -0.014 [-0.023, -0.006], office_4 -0.006 [n.s.]; by mean depth: far quartile (1.8-3.3 m) +0.056, near quartile (0.8-1.4 m) -0.019; by near-pixel fraction: few near pixels +0.053, many near pixels -0.011. The acoustic prior helps on large/far scenes and slightly hurts near-cluttered ones.
Reading (pre-registered §5): against the good scratch seed the arm sits in the PIVOT band (2-5 %, CI > 0); the main verdict is the 6-epoch-encoder arms (B1 s0/s1, B0, B2, B1rep) finishing ~21:50 UTC. The 0.25 m gap between the two scratch seeds is itself a finding: at 480 pairs a scratch run can fail outright, and the SSL-initialised arm did not.

V2a @3 % 25 % read (2026-12-08 18:27 UTC, epoch 300 of 1200): devB_B1v2a_p03_s0 val 0.619 vs scratch devB_S_p03_s0 0.519 at epoch 300 -> by the pre-registered budget rule this arm would stop. **Recorded deviation (not a change of the GO criterion):** the arm is continued to epoch 1200 because (i) HQ named the 3 % point the priority question and (ii) its curve is still falling steeply (0.906 / 0.817 / 0.733 / 0.668 / 0.619 at epochs 180-300) while scratch has plateaued near 0.44, so whether the SSL encoder catches up at low data is exactly the discovery question (§14) the early stop would leave unanswered. Verdict remains the end-of-schedule per-image paired CI vs S; if V2a does not catch up, both 3 % SSL arms are recorded as the budget where the prior hurts.
- 2026-12-08 19:43 UTC (night mode): GPU3 released to the queue -> devB_B2_p10_s1 launched there; all eight n1 cards now run devB arms. Scoring no longer needs a reserved card: `post_stage2.sh` takes over the stale ledger lock of a finished run on a process-free card (its lane is gone), so it wins freed cards against the 5-minute dispatcher poll.

3 % scratch finished (2026-12-08T21:14Z): devB_S_p03_s0 per-image TEST 0.4583 (best.pth) / 0.4815 (last.pth); val per-image 0.4576; probe same-scene 0.908 / silence 0.813 / pose+15 0.471 (collapses without its echo). Reference for the 3 % SSL arms (V2a finishing ~00:00 UTC; the lr x0.1 arm was stopped at 25 %).

HQ conference decision (2026-12-09): the additivity arm (B1 SSL encoder + A's frozen depth-pretrained decoder, A's harness, `770fb81` interface) is adopted and REPLACES J2; it is the run `geoA_a2ssl_p01_det_s0` already in progress on n1 GPU7 since 2026-12-08 21:44 UTC. Combined-table convention: the scratch reference is A's harness value (a1, per-image test 0.3149), not this lineage's scratch (0.3599) — the two differ in recipe, not data: same 480 pairs (permutation seed 12345) and the same optimizer-step budget, but A's `train_geo.py` uses warm-up 80 epochs (mine 40), its own loader/harness defaults (`ENC_CHUNK=16`, OMP 4, `/opt/conda/bin/python`) and a different code path; arms are therefore compared only within one harness.

## Verdict 2 (2026-12-08T23:00Z) — 6-epoch SSL encoders at 10 % pairs, seed 0, per-image TEST n = 1200 (`results/stage2/verdict_10pct.json`)
| arm | test MAE (best) | vs scratch s0 (0.3599): diff [95 % CI], rel, images better | unselected last ckpt | vs scratch s1 (0.5981) | probe same-scene / silence / pose+15 |
|---|---|---|---|---|---|
| B1 (T1+T2+T3, pooled, enc lr x0.1) | 0.3459 | +0.0140 [+0.0072, +0.0210], 3.9 %, 52 % | +2.7 % [0.8, 4.6] | +42.2 % | 0.951 / 0.951 / 0.378 |
| B1e1 (same, epoch-1 encoder) | 0.3478 | +0.0121 [+0.0057, +0.0183], 3.4 %, 56 % | +3.2 % | +41.8 % | 0.960 / 0.782 / 0.386 |
| B0 (T2 only = plain multichannel MAE) | 0.3644 | -0.0045 [-0.0095, +0.0005], -1.3 %, 50 % | -1.7 % [-3.2, -0.1] | +39.1 % | 0.913 / 0.860 / 0.399 |
| B2 (SSL enc frozen first half) | 0.4700 | -0.1102 [-0.1182, -0.1022], -30.6 %, 14 % | -36.7 % | +21.4 % | 0.912 / 0.920 / 0.501 |
Direct contrasts: B1 vs B0 (what the cross-heading + arrival-structure tasks add over plain masked modelling) +0.0185 [+0.0119,+0.0251] rel 5.1%; B1 vs B1e1 (6 vs 1 SSL epochs) +0.0019 (0.6 %, n.s.).
Where B1 helps (vs scratch s0): frl_apartment_5 +0.086 [+0.070, +0.101] (76 % of images), far-depth quartile +0.088, few-near-pixel quartile +0.083; it HURTS apartment_2 -0.032 [-0.041, -0.023], office_4 -0.012, and the two near-heavy quartiles (-0.02).
Reading (pre-registered §5): GO needs >= 5 % with CI > 0 on both seeds; seed 0 gives 3.9 % [2.0, 5.8] -> PIVOT band again; the gain is real (CI > 0, acoustic by the probe) but small and scene-dependent. Plain multichannel MAE (B0) gives nothing: the geometric pretext tasks carry the whole effect (5.1 % over B0). Freezing the SSL encoder for half the schedule (B2) is a method failure (-31 %). One SSL epoch already gives the full effect. Seed-1 arms and the Replica-only pool arm finish ~23:40 UTC.

## Verdict 3 (2026-12-09T00:30Z) — 3 % pair budget (144 pairs), seed 0, per-image TEST n = 1200 (`results/stage2/ci_p03_v2a_vs_S_{best,last}.json`, `split_p03_v2a_vs_S_best.json`)
| arm | test MAE best / last | vs scratch S_p03 (0.4583 / 0.4815): diff [95 % CI], rel, images better | val best (per-image) | train loss ep 1199 |
|---|---|---|---|---|
| V2a: B1 encoder (6-epoch SSL), enc lr x1.0, 1200 ep | 0.5468 / 0.5867 | -0.0885 [-0.0972, -0.0798], -19.3 %, 24 % (last: -21.8 % [-23.8, -19.9]) | 0.5523 (scratch 0.4576, -20.7 %) | 0.0028 (scratch 0.0030) |
| B1 enc lr x0.1 (stopped at epoch 300 by the budget rule) | - | val 0.779 vs 0.519 at epoch 300 | - | - |
Split: the harm is uniform -- apartment_2 -0.071, frl_apartment_5 -0.114, office_4 -0.081; every depth and near-fraction quartile -0.058 .. -0.119, 15-31 % of images better. At 10 % the same encoder gave +0.086 on frl_apartment_5; at 3 % it loses there too.
Reading (pre-registered §5 + §7d): at 3 % pairs the SSL encoder HURTS with both encoder learning rates, from the 25 % read onward (no early lead), while the train loss ends equal -> the two arms fit the 144 pairs equally and the SSL-initialised model generalises worse. "features never adapted" (the V2a signature) is ruled out; the budget curve is now 3 % hurts (-19 %) / 10 % helps (+3.9 %) / 30 % pending. KILL for the 3 % point of the current method; the prior as built is not a few-pairs prior. No further 3 % arm until an ingredient control explains what the encoder carries.

Control stage-2 arms (2026-12-09T00:20Z): `ssl_b1_poseshuf_s0` stopped by hand at epoch 2 (PID confirmed, single kill; `ep00.pth` = 1-epoch checkpoint kept, exit 143 logged by the lane) because verdict 2 showed 1 SSL epoch = 6 epochs (B1 vs B1e1 +0.6 %, n.s.); the control is matched to `devB_B1e1_p10_s0` instead and saves ~33 card-hours. Queued ahead of the 30 % B1 arm: `devB_B1pose_p10_s0` (from `ssl_b1_poseshuf_s0/ep00.pth`, B1e1 recipe: enc lr x0.1, 10 %, 400 ep, seed 0) and `devB_B1timescr_p10_s0` (guarded on `ssl_b1_timescr_s0/ep00.pth`); the time-scramble SSL line now carries `--run-epochs 1` (new flag in `ssl_pretrain.py`: stop after N epochs, LR schedule unchanged for `--epochs 6`, so its epoch-1 checkpoint is schedule-identical to B1's). Budget: 2 x 7.5 h stage 2 + 1 x 6.6 h SSL.

## Verdict 4a (2026-12-09T00:40Z) — pool-size / pool-composition control 4: B1 from the REPLICA-ONLY SSL encoder, 10 % pairs, seed 0, per-image TEST n = 1200 (`results/stage2/verdict_10pct.json`, `split_p10_B1rep_vs_S0_best.json`)
| arm | SSL pool / steps | test MAE best | vs scratch s0 (0.3599) | vs scratch s1 (0.5981) | vs pooled B1 (0.3459) | probe same-scene / silence |
|---|---|---|---|---|---|---|
| B1rep (`ssl_b1_replica_s0`: Replica train 4800 only, 40 ep = 12000 steps) | in-domain only | **0.3221** | **+0.0377 [+0.0317, +0.0442], +10.5 % [8.8, 12.2], 60 % of images** | +46.1 % | +0.0237, 7.4 %, pooled better on 37 % | 0.968 / 1.094 |
| B1 (`ssl_b1_s0`: Replica 4800 + MP3D 28800, 6 ep = 12600 steps) | pooled | 0.3459 | +3.9 % [2.0, 5.8] | +42.2 % | - | 0.951 / 0.951 |
Where: frl_apartment_5 +0.124 [+0.110, +0.137] (87 % of images), office_4 +0.002 [n.s.], apartment_2 -0.012 [-0.018, -0.007]; far-depth quartile +0.131, near quartile -0.003 [n.s.]. Same pattern as B1, 1.4-1.5x larger where it helps and the harm on apartment_2 is smaller (-0.012 vs -0.032).
Reading (pre-registered §5): seed 0 passes the GO bar (>= 5 %, CI > 0) for the first time; GO itself needs the second seed -> `ssl_b1_replica_s1` + `devB_B1rep_p10_s1` queued at the head. The equal-step pooled encoder is WORSE than the in-domain one, so adding 28 800 out-of-domain (MP3D) echoes to the unpaired pool costs 7.4 % at this budget: either the MP3D echoes pull the shared pool statistics / encoder away from Replica, or the gain scales with passes over in-domain unpaired echoes (40 vs 0.86 Replica epochs at equal steps). The MP3D-ONLY pool at equal steps (`ssl_b1_mp3d_s0`, 7 ep = 12600 steps, + stage 2) is queued to separate the two: ~scratch -> the prior must be learned from the target environments' own echoes (claim: "unpaired echoes from the deployment environments"); ~B1 -> any echoes help and the pooled loss is dilution. Budget: 2 SSL (6.1 h, 6.7 h) + 2 stage-2 (7.5 h each), seed 0/1 only.
WIN: 2 | in-domain unpaired echoes -> +10.5 % [8.8, 12.2] at 10 % pairs on seed 0 (first arm above the GO bar; second seed queued) | results/stage2/verdict_10pct.json
