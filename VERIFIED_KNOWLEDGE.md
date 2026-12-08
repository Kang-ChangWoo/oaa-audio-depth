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
| constant baseline: train-mean depth map | val MAE 0.751 m (mean scalar 0.846) | `experiments/geoprior_20261208/support_baseline.py` (CPU, val 1200) | the shuffled-echo arm's plateau (0.745) is this baseline: it predicts the average room |
| prior-free decoding of range support (expectation per 11.25 deg cell + bilinear), by angular resolution | exact 0.158 / sigma 11 deg 0.275 / 22 deg 0.464 / 45 deg 0.721 / 90 deg 0.912 / direction-free 1.023 m | same script, K 16 delay-uniform | no learned prior; direction-free is WORSE than the mean map |
| analytic echo-energy range profile is NOT the depth histogram, even in clean simulation | W1(A_sim, Phi(GT)) 0.98 m clean vs 0.38 m for the mean profile; with defects: sweep 3 ms 1.22, floor -20 dB 3.39, tail +12 dB 0.96, all three 2.38 m. A_sim mass beyond 6 m: clean 0.086, floor 0.42, all three 0.27 (Phi: 0.014) | `experiments/geoprior_20261208/evidence_profile_check.py` (CPU, 320 samples, 4 TRAIN scenes, K 16) | crude reader: Hilbert-envelope energy of one heading, untuned; with 1/r^2-weighted Phi the gap is larger (1.58 m). Says nothing about a LEARNED reader |
| label-free heading profile used directly as sector support does not give depth (A x B joint check) | val 1200, prior-free decode: energy 1.10 m, onset 1.10 m, r^2-compensated energy 3.31 m; GT-histogram oracle at the same layout 0.71 (sector) / 0.73 (hemi); constants: mean map 0.751, mean scalar 0.846; val-mean echo profile 1.11 | `experiments/geoprior_20261208/profile_as_support.py` (bd38386); result json off-repo, 3206 B, md5 `70df64841ad4717df400f4e608eab4b2` | echo content is weakly informative: shuffled-clip 1.15 m, TV to oracle 0.36-0.40 vs 0.44-0.47 shuffled; direction: energy within-clip Spearman 0.16-0.23, headings rotated 180 deg cost 2%; onset has no direction content (within-clip 0.00). Even the oracle barely beats the mean map, so at this resolution the gain must come from a prior or a learned reader. Caveat: expectation decoding, no calibration of the profile |
| J1 (joint A x B): B's label-free per-heading range-energy profiles (no model) decoded prior-free through the K 16 tof range-support interface | val MAE 1.084 m (sector by heading) vs 1.086 direction-free; train-mean map 0.751; GT support direction-free 1.023 | devB branch `experiments/devB_acoustic_prior/results/profile_support_val.json` (CPU, val 1200) | energy profiles alone carry no usable range evidence without a learned prior; heading sectors add nothing (hemisphere-scale direction is already in the mean-map regime) |

Not yet verified (do not cite): any Phase A or D test number; EchoDiffusion paper body.
