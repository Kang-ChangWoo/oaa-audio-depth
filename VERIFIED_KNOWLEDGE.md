# VERIFIED_KNOWLEDGE — HEAR360 (numbers with source, scope, counter-evidence)

| fact | value | source | scope / caveat |
|---|---|---|---|
| reference r8, 100% pairs, test MAE | 0.23682 m | `comparison/compare.json` (`oaa_r8_fin`) | Replica off3, one selected seed |
| run-to-run spread without determinism | 9.26% | detcheck 2026-10-18 | reason Phase A is `--deterministic --seed-python-rng` |
| plain depth AE is an identity map | ae_val 0.049 m | stage-1 log (run kept off-repo) | latent 256x16x32 = 131k numbers = depth map size |
| latent masking 0.75 barely changes it | ae_val 0.052 m | `geo_ae_m75_s0/train_done.json` | so "A2/A3" test decoder init, not a real prior |
| equal epochs at 10% pairs under-trains | val 1.65 m at 225 steps | first A1 launch (discarded) | fixed by equal optimizer steps (400 ep) |
| clip length = depth range | 58.3 ms = 10.0 m round trip | `data_0422.py` (48 kHz, 2799 samples) | no margin beyond 10 m |
| range resolution of the input | 0.57 m per hop, 18 frames | `data_0422.py` STFT 512/400/160 | justifies K ~ 16, not 32 |
| first-echo onset tracks nearest surface | Spearman 0.976 (within scene 0.86-0.99) | `experiments/geoprior_20261208/physcheck_onset_ild.py` | 320 samples, 4 TRAIN scenes, threshold untuned |
| ILD tracks hemisphere depth asymmetry | peak rho 0.95, null 95th pct 0.139 | same script | cosine over azimuth = hemisphere-scale direction only; elevation has no ILD cue |
| exact support vs cell-mean depth | 0.019 m (K 32 log), 4 val samples | smoke test | sanity of `depth_to_support` only |

Not yet verified (do not cite): any Phase A or D test number; EchoDiffusion paper body.

## Developer B (acoustic prior) — verified entries, branch devB/acoustic-prior

| fact | value | source | scope / caveat |
|---|---|---|---|
| label-free first-reflection onset tracks the nearest surface | Spearman 0.93 (global nearest) / 0.79 (heading hemisphere) at -20 dB below the direct peak, skip 96 samples; -30 dB saturates at the skip boundary (0.35) | `experiments/devB_acoustic_prior/checks/onset_sweep_db-20_skip96.json` (b3cf026) | 200 Replica TRAIN clips x 4 headings; own detector, independent of A's physcheck |
| 18-bin log range-energy profile tracks the hemisphere depth histogram | mean per-clip Spearman 0.81 | `checks/targets_check_n200_s0.json` (b3cf026) | one hop = 0.57 m bins; hemisphere = +-90 deg about the heading |
| broadband ILD vs left-right mean-depth asymmetry | rho -0.34 (physically expected sign), permutation null 95 % 0.06 | same file | hemisphere scale only; weaker than A's cosine-fit statistic (different measure) |
| masked-heading target is not solvable by copying | L1 to pool mean 0.072, to mirror heading 0.074, to +-90 deg heading 0.117 (log1p units; target std 0.21) | same file | copy baselines = pool mean; the SSL T1 loss must fall well below 0.072 (0.356 standardised) |
| SSL T1 learns beyond copying after one epoch | epoch-1 mean T1 0.270 (B1 s0) / 0.283 (B1 s1) vs 0.356 baseline; B0 (T1 not optimised) 0.684 | `experiments/devB_acoustic_prior/results/ssl_epoch1_losses.json` (runs off-repo) | loss-level only; no downstream number yet |
| unselected from-scratch seeds of the paper recipe spread widely; the reference checkpoint is a favourable seed on the test slice | best.pth, test-120 clean: paper 0.2211 vs control seeds 1/2 0.2613 / 0.2726 (val-120: 0.2543 vs 0.2466 / 0.2613); full-recipe CDR seeds 0.2440 / 0.2458 / 0.2593 (mean 0.2497 vs control mean incl. paper 0.2517) | branch `cdr/results-20261208`, `experiments/augcapture_ft_20261204/results/tradeoff_40ep/best_ckpt/` | single-checkpoint references carry a 0.03-0.05 m seed term on the test slice; best.pth val-120 values are selection-biased (selected on the full val split) and must not be used for arm comparisons |
| J1 (joint A x B): label-free per-heading range-energy profiles decoded prior-free through A's range-support interface | val MAE 1.084 m (primary: yaw sign -1, alpha 1, gamma 0); direction-free 1.086; yaw sign +1 1.096; r^2-weighted 3.30; sqrt 1.85 -- all above the train-mean map (0.751) and above GT support decoded direction-free (1.023) | `experiments/devB_acoustic_prior/results/profile_support_val.json` (CPU, val 1200, K 16 tof, `profile_support_eval.py`) | the 90-degree sector assignment adds nothing over direction-free (1.084 vs 1.086): waveform energy profiles alone carry no usable range evidence without a learned prior; the acoustic prior's value, if any, must come from the cross-heading task (T1), tested by the pose-shuffled control |
| stage 2 at 10 % pairs, epoch-1 SSL encoder (B1e1) vs scratch, per-image TEST n = 1200 | 0.3478 vs 0.3599 (seed 0): +3.4 % [1.6 %, 5.1 %], 56 % of images better; last.pth (no val selection) +3.2 % [1.5 %, 5.0 %]; vs scratch seed 1 (0.598, a failed seed) +42 % | `experiments/devB_acoustic_prior/results/stage2/` (score_perimage + paired_ci, 2026-12-08T17:39Z) | one SSL seed, one-epoch encoder; below the pre-registered 5 % bar against the good seed (PIVOT band); 6-epoch-encoder arms pending |
| the stage-2 gain is acoustic, not a room prior (decisive probe) | same-scene swap 0.960 / silence 0.782 / pose +15 deg 0.386 for B1e1 (correct 0.348); scratch s0 0.922 / 0.934 / 0.387 (correct 0.360) | `results/stage2/*probe_test.json` | both arms collapse to the mean-map level without their own echo |
| where the acoustic prior helps at 10 % pairs | per-image split vs scratch s0: frl_apartment_5 +0.056 [+0.042, +0.070], far-depth quartile +0.056, few-near-pixel quartile +0.053; apartment_2 -0.014, near quartile -0.019 | `results/stage2/devB_B1e1_p10_s0__perimage_split_vs_S_s0.json` | one seed; the condition to maximise is large/far scenes |
| scratch training at 480 pairs can fail outright | scratch seed 1 best per-image test 0.598 vs seed 0 0.360 (same recipe, deterministic, only the seed differs) | `results/stage2/devB_S_p10_s1__train_done.json` | single-seed scratch baselines at 10 % are unreliable; the SSL-initialised arm did not fail |
