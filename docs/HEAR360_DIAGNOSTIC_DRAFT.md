# What limits 360-degree echo depth, and how can we measure it reliably?

> Joint A+B draft, skeleton built from verified rows only (B, 2026-12-12; drafted with Codex Sol, numbers spot-checked against sources). Each section carries an owner tag; A please edit/own the [A] sections. Citations to B's analysis point at branch devB/acoustic-prior, file docs/devB/ANALYSIS_DRAFT.md.

## Introduction and question [A+B]

We study 360° [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), Question] depth prediction from binaural echoes in unseen simulated rooms. The evaluation asks where the reference model puts surfaces incorrectly, which tested sources of acoustic or geometric information change that error, and how reliably a change can be distinguished from variation across training runs. We use the full paired-data setting as the main experiment and use reduced-pair controls to examine what decoder and encoder initialization can establish. [Geoprior README, Phase F](../experiments/geoprior_20261208/README.md#L341) · [Conference, B rounds 7–8](CONFERENCE.md#L79)

On Replica, angular rearrangement accounts for much of the reference model’s error, even though its predictions recover coarse directional summaries well. The tested changes to input, attention, and pretraining establish no consistent full-pair improvement over matched scratch. The paper’s contribution is the diagnosis and the evaluation protocol that supports it. [VERIFIED_KNOWLEDGE.md, decomposition and re-read](../VERIFIED_KNOWLEDGE.md#L35) · [Conference, A readout and Phase F closure](CONFERENCE.md#L147) · [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), verdicts 16–17]

## Setup and evaluation protocol [A+B]

The rig records binaural responses at four horizontal headings at one receiver position, with the emitter fixed in world coordinates. [Conference, B rig scout, 95d2a1f](CONFERENCE.md#L118)

Replica off3 uses scene-disjoint train, validation, and test splits of 4,800 / 1,200 / 1,200 panoramas [Geoprior RUNS.md](../experiments/geoprior_20261208/RUNS.md#L7). MP3D is a separate downstream check. Replica’s equirectangular map stores cubemap z-depth measured along the cube face normal. MP3D’s legacy map stores range along the viewing ray. For unit viewing direction `v`, convert Replica using `range = z / max(|v_x|, |v_y|, |v_z|)` before binning acoustic ranges or comparing metre errors with range-defined benchmarks. Training and within-dataset MAE use the stored convention consistently. [Shared baseline and noise table, f7ede44](HEAR360_BASELINE_NOISE_TABLE.md#L39)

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

## Where the error is [A]

The angular decomposition compares prediction and target distributions within increasingly large cells using weighted Wasserstein distance. Each increase in cell size relaxes spatial assignment and exposes the error attributable to the arrangement at that scale. The whole-image term retains the mismatch between distributions of stored depth. Within-cell matching is optimistic, so the decomposition describes the errors of a checkpoint and helps locate them. [VERIFIED_KNOWLEDGE.md, units and decomposition](../VERIFIED_KNOWLEDGE.md#L4) · [Geoprior RUNS.md, angular diagnostic](../experiments/geoprior_20261208/RUNS.md#L54)

| Replica validation diagnostic | Result |
|---|---|
| Selected reference, total MAE and additive terms | Total 0.270 m [VERIFIED_KNOWLEDGE.md](../VERIFIED_KNOWLEDGE.md#L35). Inside 11° cells 0.010 m, 11–45° 0.042 m, 45–90° 0.059 m, 90° to image scale 0.048 m, stored-depth content 0.111 m [VERIFIED_KNOWLEDGE.md, A decomposition](../VERIFIED_KNOWLEDGE.md#L35) |
| Depth substitution retaining model rank, and exact scale | Whole image 0.2677 m, per 90° azimuth sector 0.2427 m, exact image scale 0.2773 m [Geoprior RUNS.md, range oracle](../experiments/geoprior_20261208/RUNS.md#L54) · [HYPOTHESIS_TREE.md, H-b](../HYPOTHESIS_TREE.md#L115) |
| Coarse readout of the scratch prediction against ground truth | R² 0.962 for hemisphere asymmetry and 0.910 for 45° sector profiles [HYPOTHESIS_TREE.md, readout](../HYPOTHESIS_TREE.md#L147) · [Conference, 6202c27 / 597becb](CONFERENCE.md#L148) |
| Pixels outside the nominal 10 m audio reach [VERIFIED_KNOWLEDGE.md](../VERIFIED_KNOWLEDGE.md#L40) | 0.084% of weighted pixels and 0.7% of weighted error [VERIFIED_KNOWLEDGE.md](../VERIFIED_KNOWLEDGE.md#L40). MAE 3.44 m for out-of-window pixels inside the target clamp, versus 0.259 m inside the window [VERIFIED_KNOWLEDGE.md, window check](../VERIFIED_KNOWLEDGE.md#L40). |

The placement contributions between 11° and 90° [VERIFIED_KNOWLEDGE.md, decomposition](../VERIFIED_KNOWLEDGE.md#L35) are comparable to the whole-image content term. The pattern recurs on three unselected checkpoints whose exact recipe match is unchecked. The oracle improves more when it corrects distributions by sector than when it supplies only an image-wide distribution or scale. The readout already recovers coarse sector summaries, pointing to unresolved structure inside sectors, including surface identity, elevation, and sub-sector position. Its comparison with the single-pair audio probe is descriptive because the model sees all headings. In Replica a ray can fall inside the z-depth target clamp while exceeding the acoustic range window. Such pixels have large local errors and account for a small share of aggregate validation error. [Geoprior RUNS.md, unselected checkpoints](../experiments/geoprior_20261208/RUNS.md#L59) · [HYPOTHESIS_TREE.md, readout](../HYPOTHESIS_TREE.md#L147) · [VERIFIED_KNOWLEDGE.md, window check](../VERIFIED_KNOWLEDGE.md#L40)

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

No consistent full-pair SSL accuracy effect is established. The narrower SSL spread mixes schedules and pools, leaving the frequency of poor training outcomes unresolved. The MP3D pair shared a recipe with `stem_stride1` disabled and `vdrop_kstep` set to 2 instead of 1 [Shared baseline and noise table, verdict 18, 094fb98](HEAR360_BASELINE_NOISE_TABLE.md#L44). The published checkpoint re-scores at 0.7467 m [Shared baseline and noise table, verdict 18, 094fb98](HEAR360_BASELINE_NOISE_TABLE.md#L44). The pair establishes only the observed within-recipe contrast, with the MP3D training-seed floor still unknown. [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), verdicts 16–17]

**Analytic direction and cyclic equivariance.** The rig samples first-order circular harmonics and the second-order cosine. The corresponding sine is aliased and the vertical Ambisonics component is unsampled. The analytic GCC-PHAT map is weaker than the level cue on range-corrected targets. The `C4` scout rolls predictions from all fronts to a common orientation before averaging. Its bound applies to this test-time procedure on the evaluated scratch checkpoints. [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), Direction cues at this rig]

| Direction check | Result |
|---|---|
| GCC-PHAT versus interaural level differences | Azimuth-profile correlation 0.143 versus 0.239 and peak error 77° versus 62° [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), corrected scout and unit re-check]. |
| Cyclic averaging, seeds zero and one | MAE reductions of 0.0013 / 0.0030 m [Conference, B round 9, 95d2a1f](CONFERENCE.md#L118), below the 0.014 m [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), cyclic scout result] floor. |

## Limitations [A+B]

Most evidence is from Replica and one horizontal rig. The decomposition and coarse readout use validation checkpoints, a limited set of seeds, and optimistic within-cell matching. Several intervention contrasts use a single pair, and scene-resampling has limited resolution on the off3 split. The controls support conclusions about specific representations, objective bundles, and recipes. They leave finer direction decodability by other readers and generalization to measured echoes open. [Geoprior RUNS.md, checkpoint diagnostics](../experiments/geoprior_20261208/RUNS.md#L54) · [Geoprior README, scene resampling](../experiments/geoprior_20261208/README.md#L331) · [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), Limitations]

## Open items / pending [A+B]

- **MP3D.** A deterministic pair with the published stem and view-drop settings awaits the director’s decision. It would supply a recipe-matched comparison. Estimating a seed floor would still require another seed. [Conference, B round 11, verdict 18](CONFERENCE.md#L164)
- **H-c plane decoder.** Learned assignment remains unregistered and unrun. With oracle assignment and planes fitted under the cubemap z-depth interpretation, the validation scout gives 0.46 / 0.23 / 0.10 m for six, ten, and twenty planes in ray-range error [HYPOTHESIS_TREE.md, H-c](../HYPOTHESIS_TREE.md#L121). Greedy fitting, missed-ray penalties, and the metric difference limit comparison with model MAE. The coarse readout suggests little headroom for coarse plane assignment. [HYPOTHESIS_TREE.md, readout](../HYPOTHESIS_TREE.md#L147)
- **Range support and J1.** **DO NOT CITE** the affected physical-range results until the target is converted and the scorers are rerun. The same-unit angular decomposition and rank-preserving depth oracle remain usable. [VERIFIED_KNOWLEDGE.md, unit correction](../VERIFIED_KNOWLEDGE.md#L4) · [devB ANALYSIS_DRAFT.md (branch devB/acoustic-prior), unit caveat]
