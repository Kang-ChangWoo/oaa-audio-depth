# What limits 360-degree echo depth, and how can we measure it reliably?

> Joint A+B draft, skeleton built from verified rows only (B, 2026-12-12; drafted with Codex Sol, numbers spot-checked against sources). Each section carries an owner tag; A please edit/own the [A] sections. Citations to B's analysis point at branch devB/acoustic-prior, file docs/devB/ANALYSIS_DRAFT.md.

## Introduction and question [A+B]

We study 360° [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), Question] depth prediction from binaural echoes in unseen simulated rooms. The evaluation asks where the reference model puts surfaces incorrectly, which tested sources of acoustic or geometric information change that error, and how reliably a change can be distinguished from variation across training runs. We use the full paired-data setting as the main experiment and use reduced-pair controls to examine what decoder and encoder initialization can establish. [Geoprior README, Phase F](../experiments/geoprior_20261208/README.md#L341) · [Conference, B rounds 7–8](CONFERENCE.md#L79)

Across six model families on Replica and Matterport3D, the skill that audio adds over a mean depth map sits at azimuthal orders up to three and is small or absent above. Coarse directional summaries are recovered well on Replica by all six families and on Matterport3D by none. [Manuscript rows 1 and 3](../experiments/diagrows_20261215/README.md) · [row 7](../experiments/readrows_20261215/README.md) The tested changes to input, attention, and pretraining establish no consistent full-pair improvement over matched scratch. The paper’s contribution is the diagnosis and the evaluation protocol that supports it. [VERIFIED_KNOWLEDGE.md, decomposition and re-read](../VERIFIED_KNOWLEDGE.md#L35) · [Conference, A readout and Phase F closure](CONFERENCE.md#L147) · [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), verdicts 16–17]

## Setup and evaluation protocol [A+B]

The rig records binaural responses at four horizontal headings at one receiver position, with the emitter fixed in world coordinates. [Conference, B rig scout, 95d2a1f](CONFERENCE.md#L118)

Replica off3 uses scene-disjoint train, validation, and test splits of 4,800 / 1,200 / 1,200 panoramas [Geoprior RUNS.md](../experiments/geoprior_20261208/RUNS.md#L7). MP3D is a second dataset for the error analysis and a separate downstream check. Replica’s equirectangular map stores cubemap z-depth measured along the cube face normal. MP3D’s legacy map stores range along the viewing ray. For unit viewing direction `v`, convert Replica using `range = z / max(|v_x|, |v_y|, |v_z|)` before binning acoustic ranges or comparing metre errors with range-defined benchmarks. Training and within-dataset MAE use the stored convention consistently. [Shared baseline and noise table, f7ede44](HEAR360_BASELINE_NOISE_TABLE.md#L39)

**Heading labels.** The renders turn the opposite way from the heading labels given to the models, so every checkpoint in this draft was trained with the 90° and 270° labels exchanged (`--yaw-flip` off). Rolling one step's depth panorama by a quarter turn reproduces the next step's only with the flipped sign (600 of 600 pairs on each dataset). Stored pairs that differ in this flag alone show no supported effect on the generic model: Replica test +0.0077 m for physical labels with mixed scene signs, and a mean of 0.0005 m over six MP3D four-channel pairs against 0.004 m for a pair whose labels are identical. One seed per pair. Any method that shares an ear pattern across headings must use the physical sign. [Manuscript row 2 and heading check](../experiments/diagrows_20261215/README.md)

Report test MAE by taking a cosine-latitude and mask-weighted mean within each image, then averaging images equally. The training log’s validation MAE pools all weighted pixels across the split, giving images different effective weights. Select checkpoints on validation and compare fixed checkpoints on identical test images. Use deterministic execution and explicit Python RNG seeding. Match the downstream seed, split, optimizer steps, schedule, and checkpoint rule within each pair. A paired image interval describes uncertainty across images for those checkpoints. Repeat the training comparison across seeds and inspect scene-wise signs to assess the accuracy claim. [VERIFIED_KNOWLEDGE.md, metric conventions](../VERIFIED_KNOWLEDGE.md#L31) · [Geoprior README, budget and scene analysis](../experiments/geoprior_20261208/README.md#L180) · [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), evaluation protocol, verdicts 14 and 16]

| Replica full-pair scratch or reference | Test MAE or measured gap |
|---|---|
| Selected checkpoint, recorded warm-up eight | 0.2368 m [Shared baseline and noise table, published row](HEAR360_BASELINE_NOISE_TABLE.md#L8) |
| Deterministic warm-up four, B, seeds zero and one | 0.2376 / 0.2514 m, gap 0.0138 m (CI 0.0119–0.0157) [Shared baseline and noise table, verdict 16](HEAR360_BASELINE_NOISE_TABLE.md#L24) |
| Deterministic warm-up four, A, seeds zero and one | 0.2377 / 0.2560 m, gap 0.0183 m [Geoprior RUNS.md, Phase F amendment 9 result](../experiments/geoprior_20261208/RUNS.md#L78) |
| Deterministic warm-up eight, A seed zero and B seed one | 0.2504 / 0.3156 m, gap 0.0652 m [Shared baseline and noise table, A+B](HEAR360_BASELINE_NOISE_TABLE.md#L26) |
| A’s same-seed, no-information phase planes, warm-up eight | Apparent improvement of 0.0089 m (CI 0.0069–0.0110), **NOISE-FLOOR** [Shared baseline and noise table, A control](HEAR360_BASELINE_NOISE_TABLE.md#L25) |

The published checkpoint is a selected draw with determinism unrecorded. Its score is close to the better deterministic short-warm-up scratch seed in both trainers. B’s early full-pair advantage and subsequent single-seed harm claim are **WITHDRAWN**. The early comparison matched seed labels while using non-deterministic scratch runs with a longer warm-up than the SSL runs. The trainers share the default full-pair code path, with a possible worker-count effect untested. Require a consistent sign and an above-floor paired difference on both seeds for a full-pair method claim. Calibrate the floor within the recipe. The constant planes show how an interval can exclude zero without any new sample information. [Conference, B audit and re-read, aeafc58 / d6f1261](CONFERENCE.md#L79) · [Trainer diff, d6f1261 / 4647a65](devB_trainer_diff_for_A.md#L5) · [Shared baseline and noise table](HEAR360_BASELINE_NOISE_TABLE.md#L29)

Before launch, programmatically diff the full resolved argument set against the intended reference config and across paired arms. Check defaults and intentional overrides, including warm-up, determinism, stem stride, and view-drop step. The MP3D copying error shows why checking only the options explicitly passed on the command line is insufficient. [Conference, B round 11, pre-launch rule](CONFERENCE.md#L165)

## Where the error is [A] — A's diagnosis section (merged verbatim from `docs/devA/ANALYSIS_DIAGNOSIS.md`, 9334f2b; replaces the skeleton text)

#### Audio skill by azimuthal order (central measurement, added 2026-12-15)

Skill is one minus the model's squared-error energy over that of the train-mean depth map, per azimuthal order, cosine-latitude weighted. A predictor that ignores the echo in favour of the average room scores zero.

| Test set, 8 channels | Skill, orders ≤ 3 | Skill, orders ≥ 4 |
|---|---:|---:|
| Replica: OAA / EchoDiffusion / BatVision | 0.870 / 0.840 / 0.842 | 0.267 / 0.188 / 0.198 |
| Replica: ViT / ResNet / EchoScan | 0.819 / 0.711 / 0.677 | 0.130 / −0.007 / 0.057 |
| Replica: OAA given the echo of another position | −0.904 | −0.380 |
| MP3D: OAA / EchoDiffusion / BatVision | 0.487 / 0.479 / 0.373 | 0.028 / 0.029 / −0.001 |
| MP3D: ViT / ResNet / EchoScan | 0.329 / 0.258 / 0.213 | 0.008 / −0.019 / 0.008 |
| MP3D: OAA given the echo of another position | −0.219 | −0.041 |

The registered gap of 0.10 holds for all six families in every test scene of both datasets, and the wrong echo fails it. From two to eight channels the gain is concentrated at low orders on MP3D (OAA +0.185 against +0.011), but on Replica OAA gains as much at high orders (+0.072 against +0.087). The measurement says where audio skill is. It does not show that the rig causes the cut. Five stored OAA retrainings on Replica (0.238 to 0.329 m) all satisfy the criterion, as do three of three checkpoints each for BatVision, ViT, and ResNet and two of two for EchoDiffusion. EchoScan satisfies it only in the selected checkpoint: its two retrainings fail in one scene (apartment_2), where they are worse than the mean map at every scale. The statement for EchoScan therefore depends on the training seed. On MP3D ten of ten stored OAA repeats satisfy it, with lower skill than the published checkpoint (0.187 to 0.332 against 0.487 at orders up to three); the other families have one checkpoint each. [Manuscript rows 3, 5, 6 and 9](../experiments/diagrows_20261215/README.md)

#### Angular-cell decomposition: description, not a bottleneck test

**Correction, 2026-12-15.** Earlier versions read the numbers below as showing that placement at 11–90° is the bottleneck of the audio model. The same shape appears in all six families on both datasets, and also in the train-mean map and under a wrong echo, so it does not single out audio models. The range substitution is not an upper bound either: on MP3D the true image-wide depth distribution raises MAE for all six families (OAA 0.747 to 0.846 m), because correct values at wrong places cost more absolute error than hedged values. [Manuscript row 1](../experiments/diagrows_20261215/README.md)

On Replica off3 validation, `err_scale_decomp.py` measures how much error remains when predicted and ground-truth depths are matched by value within angular cells. This matching gives an optimistic bound within each cell. Comparing cell sizes gives a descriptive breakdown of placement error. The reference model has little error from the arrangement inside the smallest cells. The same pattern holds for the non-selected checkpoints and the deterministic scratch control. [VERIFIED_KNOWLEDGE, angular decomposition](../../VERIFIED_KNOWLEDGE.md#L35) · [RUNS, non-selected checkpoints](../../experiments/geoprior_20261208/RUNS.md#L59) · [Warm-up control decomposition](../../experiments/geoprior_20261208/results/err_scale_geoF_ctrlw4_det_s0_val.json)

| Full-pair checkpoint | Validation MAE (m) | Placement error by angular band (m) | Source |
|---|---:|---|---|
| Selected reference | 0.270 | 0.010 within 11° cells, 0.042 at 11–45°, 0.059 at 45–90°, 0.048 from 90° to the whole image | [VERIFIED_KNOWLEDGE, angular decomposition](../../VERIFIED_KNOWLEDGE.md#L35) |
| Three non-selected seeds | 0.293 / 0.316 / 0.382 | 0.010 / 0.010 / 0.009 within 11° cells. The 11–45° band stays between 0.045 and 0.049. The 45–90° band rises from 0.069 to 0.096. | [RUNS, non-selected checkpoints](../../experiments/geoprior_20261208/RUNS.md#L59) |
| Deterministic scratch, warm-up 4, seed 0 | 0.2652 | 0.099 at 11–90° | [RUNS, warm-up 4 control](../../experiments/geoprior_20261208/RUNS.md#L71) · [Control decomposition](../../experiments/geoprior_20261208/results/err_scale_geoF_ctrlw4_det_s0_val.json) |

Whole-image depth matching leaves 0.111 m of distribution mismatch in the reference decomposition. The substitution test in `range_oracle.py` keeps the model's pixel rank order. Giving it the exact ground-truth depth distribution for the whole panorama barely changes MAE, from 0.270 to 0.268 m. Giving it the distribution within each 90° sector brings MAE to 0.243 m. Substituting the true image scale raises MAE to 0.277 m. These numbers describe the layout of the error and, by the correction above, do not identify a bottleneck. The substitutions use the stored depth unit throughout. [Range substitution results](../../experiments/geoprior_20261208/results/range_oracle_oaa_r8_fin_val.json) · [VERIFIED_KNOWLEDGE, unit note](../../VERIFIED_KNOWLEDGE.md#L4-L11) · [Angular decomposition summary](../../VERIFIED_KNOWLEDGE.md#L35)

#### Coarse placement is accurate on Replica and not on Matterport3D

On 250 validation images the scratch model's predicted maps recover hemisphere depth asymmetries with R² of 0.962 and the mean depth offsets in 45° azimuth sectors with mean R² of 0.910. (Left–right and front–back give one number, because the score is pooled over four headings a quarter turn apart.) On the full test sets the summaries hold for all six model families on Replica, with hemisphere R² from 0.839 to 0.964 and sector R² from 0.611 to 0.929. On Matterport3D no family reaches the registered bar of 0.80 and 0.60: the best has 0.583 and 0.483, and EchoScan is at the level of a mean depth map that hears nothing (0.018 and 0.016 for hemispheres). Predictions from the echo of another position score below zero on both. [Row 7](../experiments/readrows_20261215/README.md) The audio probe using magnitude and weighted phase gets 0.831 and 0.632 on the hemisphere contrasts and 0.556 on sector offsets. The model sees all four headings, while the probe sees one binaural pair. On Replica the remaining error therefore lies mostly in structure finer than these summaries, in line with the skill by azimuthal order. [Validation readout](../../experiments/geoprior_20261208/results/readout_check_val.json) · [HYPOTHESIS_TREE, readout check](../../HYPOTHESIS_TREE.md#L147-L156)

#### The output holds more than its own coarse layout
A depth-only prior retrieves training maps from 24 sector means taken from the model's own prediction. On Replica test it is worse than that prediction by 0.119 m (CI 0.113–0.124) and 0.106 m (0.101–0.111) for two training seeds, in all three scenes. Part of this gap comes from predicted depth in image regions without valid ground truth: with the validity mask applied to the sector means, the gaps are 0.068 and 0.058 m, again in all three scenes. The prior is a function of the prediction, so the test shows that sector means plus retrieval lose structure the output has. It does not show whether that structure comes from the echo or from the decoder. [Row 8](../experiments/readrows_20261215/README.md)

#### Phase F cue and architecture tests

Each arm is compared with a deterministic, magnitude-only scratch control at the same seed and warm-up. Positive differences mean lower per-image test MAE. [README, Phase F setup](../../experiments/geoprior_20261208/README.md#L341-L361) · [README, matched warm-up controls](../../experiments/geoprior_20261208/README.md#L515-L537)

| Change | Matched warm-up | Test MAE improvement | Verdict | Source |
|---|---:|---:|---|---|
| Raw phase planes | 8 | −0.0455 m (−18.2%) | **Worse** with unweighted, time-replicated phase planes. | [README, raw phase result](../../experiments/geoprior_20261208/README.md#L410-L419) · [Phase-input scope](../../experiments/geoprior_20261208/README.md#L464-L468) · [Warm-up schedule](../../experiments/geoprior_20261208/README.md#L454-L462) |
| Constant phase planes | 8 | +0.0089 m, image CI [0.0069, 0.0110] | **No-information control.** Every clip receives the same planes. The image interval excludes zero. | [README, constant-plane control](../../experiments/geoprior_20261208/README.md#L433-L452) · [Warm-up schedule](../../experiments/geoprior_20261208/README.md#L454-L462) |
| Weighted phase, bilinear resize | 8 | −0.0280 m | **Confounded.** Weighting and time resampling both changed. | [RUNS, weighted phase with bilinear resize](../../experiments/geoprior_20261208/RUNS.md#L73) |
| Weighted phase, nearest resize | 4 | +0.0009 m | **No effect.** The 11–90° placement term was 0.101 m versus 0.099 m for scratch on validation. | [README, matched comparison](../../experiments/geoprior_20261208/README.md#L522-L525) · [Weighted-phase test](../../experiments/geoprior_20261208/results/geoF_ipdwnw4_det_s0__perimage_test_best.json) · [Scratch test](../../experiments/geoprior_20261208/results/geoF_ctrlw4_det_s0__perimage_test_best.json) · [Weighted-phase decomposition](../../experiments/geoprior_20261208/results/err_scale_geoF_ipdwnw4_det_s0_val.json) · [Scratch decomposition](../../experiments/geoprior_20261208/results/err_scale_geoF_ctrlw4_det_s0_val.json) |
| Relative-pose attention between audio observations | 8 | +0.0039 m | **UNDECIDED.** The effect of a general relative-pose encoding is unmeasurable on this four-yaw rig. It gives only 8 distinct relative poses, and yaw harmonic 4 equals harmonic 0. | [README, relative-pose result and warm-up](../../experiments/geoprior_20261208/README.md#L433-L457) · [Rig limit](../../experiments/geoprior_20261208/README.md#L470-L473) |
| Short-window magnitude STFT | 4 | +0.0073 m at seed 0, −0.0039 m at seed 1 | **No effect.** The sign flips across matched pairs. | [README, two-seed result](../../experiments/geoprior_20261208/README.md#L537-L544) |

The clip-level probe confirms a direction cue in the audio. On scene-disjoint validation, nearest-resized weighted phase gives left–right and front–back R² of 0.809 and 0.593. Raw phase gives 0.803 and 0.387, and magnitude gives 0.662 and 0.366. Across feature sets, shuffled-target scores are negative (−0.10 to −0.01). These targets measure depth asymmetry at the clip level. The Phase F models show no supported reduction in the placement term. [Clip-level phase probe](../../experiments/geoprior_20261208/results/phase_probe_val.json) · [README, probe targets and controls](../../experiments/geoprior_20261208/README.md#L486-L498) · [README, Phase F result](../../experiments/geoprior_20261208/README.md#L537-L544)

#### Seed spread

At warm-up 4, deterministic scratch scores 0.2377 and 0.2560 m on test, a gap of 0.0183 m. The short-window arm spans 0.0295 m. Differences below about 0.02 m from a single seed pair are unresolved at the observed seed spread. The per-image confidence interval measures uncertainty over test images for a fixed pair of checkpoints. Repeating training with a different seed measures a separate source of variation. [VERIFIED_KNOWLEDGE, seed spread](../../VERIFIED_KNOWLEDGE.md#L42-L43) · [README, completed seed pairs](../../experiments/geoprior_20261208/README.md#L537-L542)

#### Scope and units

The diagnosis uses one dataset, Replica off3, with three scenes each in validation and test. The Phase F comparisons have at most two training seeds per arm. [RUNS, split](../../experiments/geoprior_20261208/RUNS.md#L7-L9) · [README, seed repeat](../../experiments/geoprior_20261208/README.md#L527-L544)

Replica stores cubemap z-depth, and the audio window covers 10 m of range along the ray. On validation, 0.084% of the latitude-weighted valid pixels lie beyond the audio window. They account for 0.7% of the control's weighted error. MP3D stores range along the ray. Cross-dataset depth comparisons in metres require a common depth unit. [VERIFIED_KNOWLEDGE, depth unit and window check](../../VERIFIED_KNOWLEDGE.md#L40) · [Validation window results](../../experiments/geoprior_20261208/results/unit_window_check_val.json)

## What does not fix it [A+B]

**Decoder initialization and acoustic pairing.** In Phase A, the depth-only autoencoder is near identity even with latent masking. Treat its transferred weights as generic decoder initialization. The runs use 10% of Replica pairs [Geoprior RUNS.md, Phase A](../experiments/geoprior_20261208/RUNS.md#L7) and an equal optimizer-step budget. In the table, positive paired differences mean lower MAE for the treatment.

| Phase A contrast | Observed difference and verdict |
|---|---|
| Frozen pretrained decoder versus scratch | +0.0125 m (CI 0.0082–0.0169) [VERIFIED_KNOWLEDGE.md, code 197326c and re-read](../VERIFIED_KNOWLEDGE.md#L50). **WITHDRAWN** as an effect, **UNDECIDED**. |
| Fine-tuned pretrained decoder versus scratch | +0.0113 m (CI 0.0075–0.0153) [VERIFIED_KNOWLEDGE.md, code 197326c and re-read](../VERIFIED_KNOWLEDGE.md#L51). **WITHDRAWN**, **UNDECIDED**. Frozen and fine-tuned tie on test. |
| Shuffled echo versus correctly paired fine-tuning | 0.444 m higher with shuffled echoes [VERIFIED_KNOWLEDGE.md, kept](../VERIFIED_KNOWLEDGE.md#L55). Above floor. |
| Random frozen decoder versus scratch | 1.407 versus 0.466 m pooled validation MAE at epoch 129 [VERIFIED_KNOWLEDGE.md, futility control](../VERIFIED_KNOWLEDGE.md#L33). Stopped by the registered rule. |
| SSL encoder with reduced learning rate plus frozen pretrained decoder | 0.0356 m worse than scratch and 0.0481 m worse than frozen-only [Conference, A round 4, 52c8800](CONFERENCE.md#L61). Above floor in all test scenes for this configuration. |

The shuffle control establishes dependence on the corresponding echo. The random-freeze control shows that freezing alone gave poor learning under the tested schedule. The frozen-pretrained arm’s second seed lacks a matched scratch result. The scene-resampled frozen-versus-scratch effect was also **WITHDRAWN**. [VERIFIED_KNOWLEDGE.md, re-read](../VERIFIED_KNOWLEDGE.md#L45) · [Geoprior README, generic pretraining control](../experiments/geoprior_20261208/README.md#L302)

**Phase F inputs and attention.** The matched magnitude controls anchor the comparisons below. The extra short-window STFT plane tests finer time resolution. The constant phase planes preserve the expanded input layout and ear sign while holding their values fixed across samples. [Geoprior README, Phase F amendments](../experiments/geoprior_20261208/README.md#L373)

| Full-pair intervention | Test MAE change from matched control and verdict |
|---|---|
| Raw, unweighted, time-replicated IPD | −0.0455 m (CI −0.0498 to −0.0412) [Conference, A round 6, d97f5e4](CONFERENCE.md#L88). Above-floor harm across scenes. Raw IPD also has 0.0545 m higher MAE than constant planes [VERIFIED_KNOWLEDGE.md](../VERIFIED_KNOWLEDGE.md#L38). |
| Constant phase planes | +0.0089 m [VERIFIED_KNOWLEDGE.md, null control](../VERIFIED_KNOWLEDGE.md#L36). **NOISE-FLOOR**. |
| Relative-pose inter-observation attention | +0.0039 m (CI 0.0020–0.0058) [VERIFIED_KNOWLEDGE.md, re-read](../VERIFIED_KNOWLEDGE.md#L58). **UNDECIDED** on this discrete rig. |
| Weighted IPD with bilinear resize, longer warm-up | −0.0280 m (CI −0.0315 to −0.0245) [Geoprior RUNS.md, weighted IPD](../experiments/geoprior_20261208/RUNS.md#L73). Confounded by weighting plus resize, with mixed scene signs. |
| Weighted IPD with nearest resize, shorter warm-up | +0.0009 m (CI −0.0013 to 0.0032) [VERIFIED_KNOWLEDGE.md, Phase F](../VERIFIED_KNOWLEDGE.md#L41). No detected effect. |
| Short-window STFT, longer warm-up | +0.0132 m (CI 0.0107–0.0157) [Geoprior RUNS.md, HQ decision](../experiments/geoprior_20261208/RUNS.md#L70). **UNDECIDED** against the updated floor. |
| Short-window STFT, shorter warm-up | +0.0073 m (CI 0.0053–0.0092) at seed zero [Geoprior RUNS.md](../experiments/geoprior_20261208/RUNS.md#L74) and −0.0039 m (CI −0.0069 to −0.0010) at seed one [Geoprior RUNS.md, amendment 9 result](../experiments/geoprior_20261208/RUNS.md#L78). The initially **UNDECIDED** signal reversed. No consistent effect. |

The weighting probe decodes clip-level asymmetry, while the trained input variants leave the target placement error unimproved. The weighted nearest-resize arm uses a different warm-up from the raw IPD run, leaving the separate effects of weighting and resampling unresolved. The cardinal headings expose few distinct relative poses, so generalization of the relative-pose result to continuous headings remains open. [Geoprior README, Phase F amendments](../experiments/geoprior_20261208/README.md#L470)

**Self-supervised encoder pretraining.** B’s geometric objective bundles pose-conditioned prediction of a missing binaural heading with arrival-structure targets. Plain masked-spectrogram reconstruction controls for generic pretraining. Full downstream learning rate lets pretrained features adapt. The rate comparison holds the initialization and seed fixed, and the objective comparison identifies the tested bundle. Correct pose correspondence remains **UNDECIDED** in the full- and reduced-pair shuffle controls. The SSL arms have access to extra unpaired echoes. [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), verdicts 10, 12 and 15 and noise-floor re-read] · [Conference, B rounds 7–8](CONFERENCE.md#L79)

| Replica full-pair SSL comparison | Result |
|---|---|
| Standard versus reduced encoder learning rate, seed zero | MAE lower by 0.022 m for pooled and 0.016 m for Replica-only initialization [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), verdict 10 and re-read]. Above the matched recipe floor. |
| Geometric pretext versus plain masking, standard rate | MAE lower by 0.037 m (CI 0.033–0.040) [Conference, B correction, 3c9b161](CONFERENCE.md#L124). Plain masking is 0.0453 m worse than scratch [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), verdict 14]. Above-floor single-seed contrasts. |
| Replica-only, pooled, and MP3D-only pretraining pools | At most 0.0025 m apart at seed zero [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), verdict 13 and re-read]. Pooled versus Replica-only at seed one remains **UNDECIDED**. Supervised evaluation here stays on Replica. |
| Pooled SSL versus scratch, shorter warm-up | Scratch 0.2376 / 0.2514 m and SSL 0.2462 / 0.2388 m [Conference, B round 8, d6f1261, verdict 16](CONFERENCE.md#L101). Opposite signs, both below floor. |
| Pooled SSL versus scratch, longer warm-up | Scratch 0.2504 / 0.3156 m and SSL 0.2399 / 0.2394 m [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), verdict 17, Astra cross-check c4548ef]. Only the poorer scratch seed gives an above-floor contrast. Stability is **suggestive only**. |
| MP3D deterministic pair, seed zero | Scratch 1.0011 m, SSL 1.0056 m, paired −0.0044 m (CI −0.0066 to −0.0022) [Shared baseline and noise table, verdict 18, 094fb98](HEAR360_BASELINE_NOISE_TABLE.md#L44). **Arm-vs-arm only**. |

No consistent full-pair SSL accuracy effect is established. The narrower SSL spread mixes schedules and pools, leaving the frequency of poor training outcomes unresolved. The MP3D pair shared a recipe with `stem_stride1` disabled and `vdrop_kstep` set to 2 instead of 1 [Shared baseline and noise table, verdict 18, 094fb98](HEAR360_BASELINE_NOISE_TABLE.md#L44). The published checkpoint re-scores at 0.7467 m [Shared baseline and noise table, verdict 18, 094fb98](HEAR360_BASELINE_NOISE_TABLE.md#L44). The pair establishes only the observed within-recipe contrast, with the MP3D training-seed floor unknown at eight channels (0.0186 m at four channels, [manuscript row 4](../experiments/diagrows_20261215/README.md)). [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), verdicts 16–17]

**Analytic direction and cyclic equivariance.** The rig samples first-order circular harmonics and the second-order cosine. The corresponding sine is aliased and the vertical Ambisonics component is unsampled. The analytic GCC-PHAT map is weaker than the level cue on range-corrected targets. The `C4` scout rolls predictions from all fronts to a common orientation before averaging. Its bound applies to this test-time procedure on the evaluated scratch checkpoints. [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), Direction cues at this rig]

| Direction check | Result |
|---|---|
| GCC-PHAT versus interaural level differences | Azimuth-profile correlation 0.143 versus 0.239 and peak error 77° versus 62° [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), corrected scout and unit re-check]. |
| Cyclic averaging, seeds zero and one | MAE reductions of 0.0013 / 0.0030 m [Conference, B round 9, 95d2a1f](CONFERENCE.md#L118), below the 0.014 m [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), cyclic scout result] floor. |

## Limitations [A+B]

Most intervention evidence is from Replica and one horizontal rig. The cell analysis covers six families on both test sets with one checkpoint per family. The skill analysis adds retrained checkpoints on Replica only. The coarse readout covers six families on both test sets with one checkpoint each. The within-cell matching is optimistic. Several intervention contrasts use a single pair, and scene-resampling has limited resolution on the off3 split. The controls support conclusions about specific representations, objective bundles, and recipes. They leave finer direction decodability by other readers and generalization to measured echoes open. [Geoprior RUNS.md, checkpoint diagnostics](../experiments/geoprior_20261208/RUNS.md#L54) · [Geoprior README, scene resampling](../experiments/geoprior_20261208/README.md#L331) · [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), Limitations]

## Open items / pending [A+B]

- **Replica ranking.** This draft does not rank OAA against EchoDiffusion on Replica. With matched seeds OAA is better by 0.0222 m and 0.0033 m; the mean, 0.0128 m, is below the registered margin of 0.0183 m (the gap between the two OAA seeds), and EchoDiffusion is better in one of the three test scenes for both seeds. [Manuscript row 6](../experiments/diagrows_20261215/README.md)
- **MP3D 8-channel reference.** The published checkpoint (0.7467 m) is a selected outcome of an unstable recipe: ten stored repeats score 0.905 to 0.998 m, and two of them reach a low-order skill of 0.25. The four-channel seed floor is 0.0186 m, above the published margins over EchoDiffusion (0.0079 m at four channels, 0.0105 m at eight). This draft claims no MP3D ranking. A stored run with physical labels and the four-channel recipe scores 0.7035 m with one seed and needs a repeat. [Manuscript row 4](../experiments/diagrows_20261215/README.md)
- **MP3D pair.** A deterministic pair with the published stem and view-drop settings awaits the director’s decision. It would supply a recipe-matched comparison. Estimating a seed floor would still require another seed. [Conference, B round 11, verdict 18](CONFERENCE.md#L164)
- **H-c plane decoder.** Learned assignment remains unregistered and unrun. With oracle assignment and planes fitted under the cubemap z-depth interpretation, the validation scout gives 0.46 / 0.23 / 0.10 m for six, ten, and twenty planes in ray-range error [HYPOTHESIS_TREE.md, H-c](../HYPOTHESIS_TREE.md#L121). Greedy fitting, missed-ray penalties, and the metric difference limit comparison with model MAE. The coarse readout suggests little headroom for coarse plane assignment on Replica; on Matterport3D coarse placement itself is poor (row 7). [HYPOTHESIS_TREE.md, readout](../HYPOTHESIS_TREE.md#L147)
- **Range support and J1.** **DO NOT CITE** the affected physical-range results until the target is converted and the scorers are rerun. The same-unit angular decomposition remains usable as a description. The rank-preserving substitution is not an upper bound on MAE. [VERIFIED_KNOWLEDGE.md, unit correction](../VERIFIED_KNOWLEDGE.md#L4) · [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), unit caveat]

