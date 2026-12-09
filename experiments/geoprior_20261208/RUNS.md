# RUNS — geoprior_20261208 run ledger (every launch, valid or not; nothing deleted)

The repository is public, so machines are labelled, not named: **node A** = the node that holds
the valid Phase A runs, **node B** = the node of the first attempts, **shared** = the shared
filesystem checkout of this repo. The label -> machine mapping and absolute paths are in HQ's
private notes. "HQ report" = stated by HQ, not re-read from disk by the developer session.
Common to all Phase A launches: `hq_launch/phaseA.sh <card> <arm> 0`, data = Replica 0422 off3
(12 / 3 / 3 scenes, 4800 / 1200 / 1200), `--pair-frac 0.1` (480 pairs, permutation seed 12345),
r8 recipe (`configs/replica/oaa_r8_fin.json`) except where noted. Criteria: README prereg.

## Invalid launches (kept on node B's local copy of the repo, under the directory named)

| batch (directory) | code SHA | what ran | why invalid | source |
|---|---|---|---|---|
| `old_4scene_20261208/` | before `bd8c94c` | stage 1 (plain AE, ae_val 0.0491 m) + A1..A4 | node-local data copy had 4 of 18 scenes: off3 split broken (test empty, val/train scenes wrong). Also equal-epoch budget (40 ep = 580 steps): A1 val 1.65 m at ep 15 | HQ report; guard added in `bd8c94c` |
| `old_slowval_20261208/` | `1587d3f` | stage 1 + A1..A4, 400 ep / warmup 40 | full 1200-sample val every epoch -> ~900 s/epoch (~100 h per arm); warmup 40 was a typo for 80 | HQ report; fixed in `d4afe78` |
| `old_prefix_20261208/` | `d4afe78` | A1..A4 with the plain-AE decoder | stopped on the PI's three fixes: stage 1 was an identity map, runs were not deterministic (9.26% spread > 5% bar), no per-image CI | HQ report; fixed in `197326c` |
| `old_n12slow_20261208/` | `197326c` | stage 1 `geo_ae_m75_s0` (valid, see below) + A1..A4 | CPU-bound node: ~710 s/epoch; A3/A4 died with CUDA OOM (cards shared with another job). Arms restarted from scratch on node A | HQ report |

No number from these four batches is used anywhere. The one sentence in README that quotes the
first batch (val 1.65 m) uses it only as the symptom that motivated the step-budget amendment.
Sizes / md5 of the kept directories: to be filled by HQ (not reachable from the developer session).

## Valid

| run | code SHA | node, cards | command | budget | status | outputs (relative to shared checkout) |
|---|---|---|---|---|---|---|
| `geo_ae_m75_s0` (stage 1, latent mask 0.75) | `197326c` | trained on node B, copied to shared | `hq_launch/stage1.sh <card>` | 20 ep, < 1 GPU-h | done: ae_val 0.0520 m. **Judged near-identity** (plain AE 0.049 m): valid as a run, weak as a prior | `comparison_geoprior/geo_ae_m75_s0/geo_dec.pth` 15,710,539 B, md5 `1467a5769f43298ce25df03171abc405`; `train_done.json` |
| `geoA_a1_p01_det_s0` (scratch decoder) | `197326c` | node A, card 2 | `hq_launch/phaseA.sh 2 a1 0` | 400 ep, ~7.5 GPU-h | running, ep 100: val 0.609 m | `comparison_geoprior/<run>/`, `hq_launch/logs/<run>.log` |
| `geoA_a2_p01_det_s0` (decoder init, frozen) | `197326c` | node A, card 4 | `... 4 a2 0` | same | running, ep 100: val 0.401 m | same pattern |
| `geoA_a3_p01_det_s0` (decoder init, fine-tuned) | `197326c` | node A, card 6 | `... 6 a3 0` | same | running, ep 100: val 0.472 m | same pattern |
| `geoA_a4_p01_det_s0` (a3 + shuffled echo) | `197326c` | node A, card 7 | `... 7 a4 0` | same; early-stop eligible from ep 130 (amendment 4) | running, ep 100: best val 0.745 m, flat | same pattern |

Interim values are validation MAE of the EMA weights from the training log (**pooled over pixels**, not the per-image table metric), not verdicts. Epoch 190 (val best): A1 0.379, A2 0.317, A3 0.340, A4 0.734; the A1-A2 gap shrank from 34% (epoch 100) to 16%, A1 still falling 0.010 m per 10 epochs vs 0.002 for A2/A3. Epoch 229: A1 0.352, A2 0.314 (flat since epoch ~210; best 0.3141 at 219), A3 0.336, A4 0.730; gap A1-A2 10.7%, A1 still falling ~0.005 m per 10 epochs. Speed (first val check below a level, A1 / A2 / A3): 0.50 m 119 / 89 / 99; 0.40 m 179 / 109 / 129; 0.35 m not yet / 129 / 169. Epoch 259: A1 0.342, A2 0.316 (best 0.3141 at 219), A3 0.336, A4 0.727; gap A1-A2(best) 8.3%, A1 slowing to ~0.002-0.007 m per 10 epochs. Decoder distance from the stage-1 weights (relative L2, best.pth): A2 0, A3 0.27, A1 0.30. Epoch 279: A1 0.341 (ep 269), A2 0.318 (rising slowly from its 0.3141 best), A3 0.337, A4 0.726. Scoring after the runs end: `hq_launch/phaseA_post.sh <card>` (eval only, ~15 min). **Training finished (all four arms, 400 epochs, no early stop).** Best pooled val MAE (epoch) / last-epoch val: A1 0.3395 (289) / 0.3466; A2 0.3141 (219) / 0.3274; A3 0.3358 (239) / 0.3458; A4 0.7241 (399). Gap A1-A2 at each arm's own best: 7.5% (pooled val, one seed; not the table metric, no CI yet). Every echo-using arm drifts up after its best (over-fitting to 480 pairs). `best.pth` size / md5: A1 61,520,149 B `cec2af76cce88af93ed9d997aa4c9111`; A2 61,520,213 B `5482ead1ab74c70eaf8841926d7b420d`; A3 61,520,213 B `bd2e38b86a3978075324c69095587e49`; A4 61,520,213 B `916d0fd7f56efab14013e0bc01e0332f`. **Scored 2026-12-09 (`phaseA_post.sh`, node C card 5; log 6125 B, md5 `7a3d8244b6f8504f00386813661f915f`).** Per-image test MAE of best.pth: A1 0.3149, A2 0.3024, A3 0.3036, A4 0.7476 (per-image val: 0.3548 / 0.3282 / 0.3479 / 0.7503). Paired CI on test: A1 vs A2 +0.0125 m [0.0082, 0.0169], 4.0%; A1 vs A3 +0.0113 m [0.0075, 0.0153], 3.6%; A3 vs A2 +0.0012 m [-0.0032, 0.0053]; A4 vs A3 +0.444 m. **Decision against the pre-registered bar (>= 5% and CI lower > 0): NOT passed** (CI clears 0, size 4.0% is under 5%; one seed). The val gap (7.5%) overstates the test gap, and on test the frozen and fine-tuned decoders tie. Echo probe (test): A1 correct 0.3149 / same-scene echo 0.9451 / silence 0.7620 / pose +15 deg 0.3398; A2 0.3024 / 0.9496 / 0.7575 / 0.3248: both arms read the echo. On completion this table gets:
stop epoch, best-val epoch, `best.pth` size + md5, test MAE (`score_perimage.py`), the
`paired_ci.py` outputs and the decision.

## Prepared, not launched (code committed, no run exists)

| what | launcher | code SHA | budget | note |
|---|---|---|---|---|
| stage 1 V2, input-patch mask | `hq_launch/stage1_v2.sh` | `8fb91bb` | ~1 GPU-h | deprioritised (HYPOTHESIS_TREE L1c) |
| stage 1 for D, range support -> depth | `hq_launch/stage1_sup.sh` | this commit (depth-only loader) | 20 ep; loader measured 3.2 s per 40 batches of 16 (CPU), so GPU-bound, est. <= 1 GPU-h | requested; gives the ceiling curve; runs on any node holding the depth maps of the 12 train + 3 val scenes |
| stage 1 for D, bin-count control (K 32, log bins) | `K=32 SPACING=log hq_launch/stage1_sup.sh <card>` | `f4444ab` or later | same, <= 1 GPU-h | parallel with the K 16 run: does the prior need finer range than the input resolves (0.57 m/hop)? Reading: ceiling(K32) within 5% of ceiling(K16) at 90 deg -> keep K 16 |
| stage 1 for D, first-arrival support | `KIND=onset hq_launch/stage1_sup.sh <card>` | this commit | <= 1 GPU-h | parallel with the two above. Input = nearest range per direction (what an onset measures). Reading: at 90 deg, ceiling(onset) <= ceiling(hist) -> the prior loses nothing by taking the acoustically observable input, and D switches to it |
| Phase E pair-budget sweep: `geoE_a1_p005`, `geoE_a2_p005`, `geoE_a1_p001`, `geoE_a2_p001` (`_det_s0`) | `hq_launch/phaseE.sh <card> <a1\|a2> <5\|1> 0` | this commit | 192,000 samples each (800 / 4000 epochs), ~7.5 GPU-h per run, 30 total | **requested, first priority.** Prereg: README "Phase E". Splits the Phase A finding into speed / pair efficiency / stability |
| Phase A control `geoA_a5_p01_det_s0`: decoder frozen at random init | `hq_launch/phaseA.sh <card> a5 0` | this commit | 400 ep, ~7.5 GPU-h | **requested.** Separates pretrained content from the effect of not training the decoder (README "Phase A control a5"). Flag not yet exercised on a GPU |
| Stage 1 V2 + frozen arm `geoA_a2in75_p01_det_s0` (prior-quality dose test) | `hq_launch/stage1_v2.sh <card>` then `GEO_RUN=geo_ae_in75_s0 TAG=in75 hq_launch/phaseA.sh <card> a2 0` | this commit | ~1 + 7.5 GPU-h | **requested, after a5.** README "Phase A arm a2in75" |
| **HQ decision 2026-12-09:** Phase A recorded as 4.0%, bar not passed. Combined arm `geoA_a2ssl_p01_det_s0` (B1 SSL encoder + frozen depth-pretrained decoder, this harness, 7.5 GPU-h, one run) is queued by Developer B on B's cards (B's RUNS.md); not launched from this session, to avoid two writers. The combined table uses this harness only: references are `geoA_a1` 0.3149 and `geoA_a2` 0.3024 (per-image test); B's own scratch (0.360) is a different recipe and is not mixed in. Additive prediction ~0.29 m |  |  |  |  |
| **Mid-run reading 2026-12-09 (pooled val, not a verdict):** frozen seed 1 follows frozen seed 0 within 0.005 m from epoch 119 on (ep 119 / 159 / 199: seed 0 0.359 / 0.327 / 0.315, seed 1 0.364 / 0.321 / 0.311; scratch seed 0 0.495 / 0.413 / 0.371). Combined arm (B's run) at ep 89 / 119: 0.667 / 0.508, i.e. on the scratch curve, not the frozen one, so far (encoder lr x0.1). Epoch time: 70 epochs per 90 min = ~77 s (the 127 s in the log is a validation epoch), so a run needs ~8.5 h |  |  |  |  |
| **HQ paper check 2026-12-09, recorded before launch:** queue reordered (node C, this session's two cards, node-local worker): `geoE_a2_p001_det_s0`, `geoE_a1_p001_det_s0`, `geoA_a1_p01_det_s1`, stage 1 `geo_ae_scr16_s0` (`hq_launch/stage1_scr.sh`) + `geoA_a2scr_p01_det_s0` (`GEO_RUN=geo_ae_scr16_s0 TAG=scr hq_launch/phaseA.sh <card> a2 0`), `geoE_a2_p005_det_s0`, `geoE_a1_p005_det_s0`, stage 1 `geo_ae_in75_s0` + `geoA_a2in75_p01_det_s0`. ~8.5 GPU-h per stage-2 run, ~1 per stage 1, one seed each. Prereg: README 'Control: is the gain geometric' and Amendment 8 (scene-resampled CI; `paired_ci.py --cluster scene`). Seed 0 re-read by test scene: frozen vs scratch +4.9 / +3.6 / +3.4%; fine-tuned vs scratch +3.5 / +8.2 / -4.4% |  |  |  |  |
| **Frozen seed 1 finished and scored 2026-12-09** (`geoA_a2_p01_det_s1`, 400 epochs, best pooled val 0.3086 at epoch 239; best.pth 61,520,341 B, md5 1e1b5c2c3b848939e1199b4c62c1af6e; scored on this session's card with batch 2 beside the running Phase E job, the first attempt at batch 8 ran out of memory and wrote nothing; log 1650 B, md5 9babe283b189f874187c82167c376808, node-local). Per-image test **0.2942** (val 0.3208). Frozen seed 0 is 0.3024: the two frozen seeds differ by 0.0082 m [0.0047, 0.0119] (2.7%), i.e. the seed term of the frozen arm is two thirds of the seed-0 effect (0.0125 m). Against scratch seed 0 (not the seed-matched comparison): +0.0207 m [0.0168, 0.0246], 6.6%, scenes +5.0 / +8.9 / +4.7%. **No verdict yet: the pre-registered reading needs scratch seed 1** (queued third). Phase E 1% frozen started 04:14 on the same card, 7 s per epoch (~8 h) |  |  |  |  |
| J2 (A x B, run by Developer B): this stage-2 trainer with B's SSL encoder | `train_geo.py ... --init <B ssl last.pth> --init-encoder-only --enc-lr-mult 0.1` (B's own flag names), or `ENC_INIT=<ckpt> TAG=ssl hq_launch/phaseA.sh <card> <a1\|a2> 0` | this commit | as Phase A, 7.5 GPU-h per arm | interface only; key split checked on a Phase A checkpoint (125 encoder-path tensors = B's count, 179 others untouched, so the frozen stage-1 decoder is preserved). Not run on a GPU by A |
| D arms d / dshuf / dscr / dft | `hq_launch/phaseD.sh` | `5e74f8e` | 7.5 GPU-h per arm, early-stop rule | held: evidence operator owned by another line (HYPOTHESIS_TREE L2) |

## CPU-only checks already run

| what | script | result | where |
|---|---|---|---|
| onset / ILD physics check, 320 train-scene samples | `physcheck_onset_ild.py` | Spearman 0.976 (onset vs nearest depth); ILD peak rho 0.95, null 0.139 | VERIFIED_KNOWLEDGE.md |
| `depth_to_support`, D forward, stage-1 weight load | inline smoke tests (not kept as files) | pass | commit messages `57da2ba`, `5e74f8e` |
| prior-free support decoding + constant baselines, val 1200 | `support_baseline.py` | mean map 0.751 m; support exact 0.158 / 11 deg 0.275 / 22 deg 0.464 / 45 deg 0.721 / 90 deg 0.912 / direction-free 1.023 m | VERIFIED_KNOWLEDGE.md |
| simulated echo-energy profile vs depth histogram, clean and with capture defects | `evidence_profile_check.py` | W1 clean 0.82 m (mean-profile baseline 0.38); sweep 3 ms 0.83; floor -20 dB 3.23; tail +12 dB 0.80; all three 1.95; mass beyond 6 m 0.081 / 0.40 / 0.24. **Recomputed** with origin at the direct arrival and sweep delay removed; the first version (0.98 / 1.22 / 3.39 / 0.96 / 2.38) is superseded. json off-repo 942 B, md5 `aeb9a20fcf4350ccf9e7b0e90ba78470` | VERIFIED_KNOWLEDGE.md |
| prior-free decoding of FIRST-ARRIVAL support, val 1200 | `support_baseline.py --kind onset` | exact 0.339 / 11 deg 0.360 / 22 deg 0.481 / 45 deg 0.678 / 90 deg 0.854 / direction-free 0.967 m | this file; coarser than 22 deg it is no worse than the histogram input |
| A x B joint check: label-free heading profiles as sector support, val 1200 | `profile_as_support.py --n 1200` (code `bd38386`, registered before running; CPU, ~1 min) | energy 1.13 / onset 1.10 / energy x r^2 3.29 m; oracle 0.71-0.73; shuffled-clip 1.17; mean profile 1.14. **Recomputed** with area-preserving rebinning; first version (1.10 / 1.10 / 3.31, json md5 `70df6484...`) superseded, kept on disk | reading (iii): needs a learned reader. Result json off-repo: `results/profile_as_support_val1200_v2.json`, 3200 B, md5 `e54981616880e3d96ef69702ca7483f3`; VERIFIED_KNOWLEDGE.md |
| prior-free support decoding on TEST 1200 (for comparison with test numbers) | `support_baseline.py --split test [--kind onset]` | hist exact 0.158 / 11 deg 0.276 / 22 deg 0.462 / 45 deg 0.713 / 90 deg 0.900 / direction-free 1.009; onset 0.331 / 0.356 / 0.477 / 0.672 / 0.845 / 0.958; mean map 0.751 | VERIFIED_KNOWLEDGE.md |

## Night launches on node C card 5 (2026-12-09, this session's own card: its mic-count run `0820_mgrep_m18_s1` finished there)

| what | code SHA | command | budget | status |
|---|---|---|---|---|
| Phase A scoring (test + val per-image, paired CI, where-split, echo probe, md5) | this commit | `bash hq_launch/phaseA_post.sh 5` | eval only, took ~20 min | done, results in the Phase A paragraph above |
| `geoA_a5_p01_det_s0` (decoder frozen at random init) | `8453e20` | `bash hq_launch/phaseA.sh 5 a5 0` | 400 ep planned | **stopped at epoch 129, futility (README amendment 7, rule written at epoch 35).** Pooled val 1.907 / 1.803 / 1.722 / 1.589 / 1.477 / 1.407 m at epochs 9 / 29 / 59 / 79 / 99 / 129; at epoch 129 scratch was 0.466 and frozen-pretrained 0.348. No test score (not a finished run). `best.pth` 61,520,277 B, md5 `6d2949c4b4ecf16a5df35f2be558c313`; `last.pth` and log kept |
| after a5: score a5 against a2 and a1 (`hq_launch/score_pair.sh 5 ...`), then `geoA_a2_p01_det_s1` (`hq_launch/phaseA.sh 5 a2 1`) | this commit | chained on card 5 | 400 ep ~7.5 GPU-h | a5 scoring skipped (run stopped); `geoA_a2_p01_det_s1` running since 2026-12-09 |
| `geoA_a1_p01_det_s1` (`hq_launch/phaseA.sh 4 a1 1`) on node C card 4, this session's other card, once its mic-count run `0820_mgrep_m20_s2` exits | this commit | chained on card 4 | 400 ep ~7.5 GPU-h | queued behind the mic-count run |
| seed-1 pair scoring (`hq_launch/score_pair.sh <card> geoA_a1_p01_det_s1 geoA_a2_p01_det_s1`) | this commit | by whichever chain ends last | eval ~10 min | queued |
| queue change 2026-12-09: the mic-count run on card 4 is at epoch 34 of 40 (~2 h per epoch), so card 4 frees ~12 h from now. Both cards now run one shared ordered queue, each taking the first run that does not exist yet when it is free: `geoA_a1_p01_det_s1` (`phaseA.sh <card> a1 1`), then Phase E `geoE_a2_p001`, `geoE_a1_p001`, `geoE_a2_p005`, `geoE_a1_p005` (`phaseE.sh <card> <arm> <pct> 0`); after each run, any complete pair is scored with `score_pair.sh` | this commit | node C cards 4 and 5 | ~7.5 GPU-h per run (Phase E prereg) | queued; replaces the two fixed chains above |

## Invalid / stopped

| what | when | reason |
|---|---|---|
| CPU per-image val scoring of a1 / a2 / a3 on the analysis node (3 processes) | 2026-12-08, stopped after ~10 min on HQ's request, no output written | **invalid: opened a GPU context (254 MiB each) on a card reserved for another researcher, without a ledger lock.** Compute was on CPU, but the pin-memory DataLoader initialised CUDA. Fixed: `SCORE_DEVICE=cpu` now hides all cards; val scoring moved into `hq_launch/phaseA_post.sh` (locked card on node A) |
| second CPU scoring attempt (5 processes x 16 threads, cards hidden) | 2026-12-09, stopped after ~90 min, no output | **invalid: over the node's CPU allowance (32), too slow to finish.** Replaced by GPU scoring on this session's own freed card |
