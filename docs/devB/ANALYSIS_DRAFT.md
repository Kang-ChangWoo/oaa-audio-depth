# Analysis

## Question

What does self-supervised pretraining on echoes without depth labels buy for 360-degree echo depth when all paired training examples are available? What makes the comparison with training from scratch trustworthy? The full-pair experiments establish no consistent accuracy effect for the tested geometric pretraining recipe. They show that the encoder learning rate and the choice of pretraining objective can materially change the outcome. The central evaluation issue is whether those changes survive a comparison with deterministic scratch runs under the same recipe. [RUNS, panoramic setup](../../experiments/devB_acoustic_prior/RUNS.md#L178) · [RUNS, verdict 16 and noise-floor re-read](../../experiments/devB_acoustic_prior/RUNS.md#L296-L329) · [RUNS, Astra cross-check](../../experiments/devB_acoustic_prior/RUNS.md#L362-L368)

The related-work comparison motivates the controls. SSL-SAR reconstructs a hidden microphone signal, and GRAM and AudioSphere provide precedents for multichannel masked reconstruction. Here the geometric pretext combines pose-conditioned prediction of a missing binaural heading with arrival-structure targets. Plain masked-spectrogram pretraining tests what generic reconstruction buys under the same downstream task. The scratch arm tests the value of the resulting initialization when the paired data are already available. [RELATED_WORK, closest objectives](RELATED_WORK.md#L10-L14) · [RUNS, verdict 12](../../experiments/devB_acoustic_prior/RUNS.md#L248-L254)

## Evaluation protocol findings

The full-pair comparison uses deterministic training, explicit seeding of Python's random number generator, and the same downstream seed within each scratch and pretrained pair. The pair also shares the training recipe, including warm-up, and is scored by per-image test mean absolute error (MAE) on the same test images. Pairing test images estimates the uncertainty in comparing particular checkpoints. Comparing training seeds shows how much the result moves when training is repeated. The registered rule requires the effect to have the same sign across the two seeds and exceed the recipe's observed scratch gap on each. That gap is an empirical floor for this evaluation, with limited precision as an estimate of training variability. [RUNS, comparator audit and verdict 14](../../experiments/devB_acoustic_prior/RUNS.md#L238-L272) · [RUNS, verdict 16 and noise-floor rule](../../experiments/devB_acoustic_prior/RUNS.md#L296-L309) · [RUNS, Astra cross-check](../../experiments/devB_acoustic_prior/RUNS.md#L362-L368)

| Check | Observed test MAE difference | Source |
|---|---:|---|
| Deterministic scratch across seeds, warm-up 4 | 0.0138 m | [RUNS, verdict 16](../../experiments/devB_acoustic_prior/RUNS.md#L297) |
| Deterministic scratch across seeds, warm-up 8 | 0.065 m | [RUNS, verdict 17](../../experiments/devB_acoustic_prior/RUNS.md#L350-L354) |
| Developer A's constant-plane, no-information control | +0.0089 m, with an image-level interval excluding zero | [RUNS, noise-floor rule](../../experiments/devB_acoustic_prior/RUNS.md#L309) |

The constant-plane control shows how a small difference can look convincing at the image level. The early +8–12% full-pair claim was **withdrawn**. The pretrained runs used warm-up 4 and deterministic execution while the scratch references used warm-up 8 and non-deterministic execution. A shared seed label left both differences in place. The published checkpoint is also a selected non-deterministic run. Its 0.2368 m is close to the 0.2376 m achieved by deterministic scratch at seed 0 under warm-up 4. Scratch at seed 1 scores 0.2514 m under that same recipe. The selected checkpoint gives useful reference context, while the seed-matched pair supplies the estimate for each seed. [VERIFIED_KNOWLEDGE, Developer B withdrawal](../../VERIFIED_KNOWLEDGE.md#L47) · [RUNS, comparator audit](../../experiments/devB_acoustic_prior/RUNS.md#L238-L241) · [RUNS, verdicts 14 and 16](../../experiments/devB_acoustic_prior/RUNS.md#L265-L269)

The stored Replica panorama uses **cubemap z-depth**, the distance measured along the relevant cube face's normal. Echo travel time gives distance along the viewing ray. For a unit ray `v`, the conversion is `range = z / max(|v_x|, |v_y|, |v_z|)`. The correction varies with ray direction, so treating stored depth as range can put a surface in the wrong range bin and distort a range-versus-placement analysis. The floor-flatness check and Astra's independent held-out plane fits support the z-depth reading. Training and the reported depth MAE use the same stored target across arms and are unaffected. The corrected onset and range-energy checks retain their qualitative readings. The earlier J1 profile-as-support result carries a **UNIT** caveat because its scorer treated z-depth as range. Its physical interpretation remains pending a corrected check. [VERIFIED_KNOWLEDGE, Developer B unit caveat](../../VERIFIED_KNOWLEDGE.md#L28) · [VERIFIED_KNOWLEDGE, depth conversion](../../VERIFIED_KNOWLEDGE.md#L58) · [RUNS, unit re-check and Astra cross-check](../../experiments/devB_acoustic_prior/RUNS.md#L357-L363)

## What pretraining does and does not do

The contrasts that clear the warm-up 4 floor are comparisons within the tested recipe at seed 0. The learning-rate control holds the pretrained weights and seed fixed. Using x1.0 lets the encoder adapt at the standard rate. Using x0.1 constrains that adaptation. This is the pinned-encoder trap, where the fine-tuning recipe itself penalizes the pretrained initialization. The geometric pretext also produces a better initialization than plain masking in the matched comparison. Plain masking is worse than deterministic scratch in that seed. [RUNS, verdict 10](../../experiments/devB_acoustic_prior/RUNS.md#L201-L205) · [RUNS, noise-floor re-read](../../experiments/devB_acoustic_prior/RUNS.md#L323-L329)

| Full-pair comparison at seed 0 | Test MAE difference | Source |
|---|---:|---|
| Pooled encoder, x1.0 versus x0.1 | 0.022 m lower at x1.0 | [RUNS, verdict 10 and noise-floor re-read](../../experiments/devB_acoustic_prior/RUNS.md#L323) |
| Replica-only encoder, x1.0 versus x0.1 | 0.016 m lower at x1.0 | [RUNS, verdict 10 and noise-floor re-read](../../experiments/devB_acoustic_prior/RUNS.md#L323) |
| Geometric pretext versus plain masking, both x1.0 | 0.037 m lower with the geometric pretext (CI 0.033-0.040) | [RUNS, verdict 12 and noise-floor re-read](../../experiments/devB_acoustic_prior/RUNS.md#L324) |
| Plain masking at x1.0 versus deterministic scratch | 0.0453 m higher with plain masking | [RUNS, verdict 14](../../experiments/devB_acoustic_prior/RUNS.md#L272-L279) |

The geometric comparison changes the pretext as a bundle. The matched pose-shuffle control tests whether correct pose-to-heading correspondence is responsible. The full-pair contrast is **UNDECIDED** under the floor rule, as is the earlier low-data shuffle contrast. The above-floor result therefore distinguishes the pretraining objectives as tested. The role of correct pose correspondence remains unresolved. [RUNS, verdict 15](../../experiments/devB_acoustic_prior/RUNS.md#L287-L294) · [RUNS, noise-floor re-read](../../experiments/devB_acoustic_prior/RUNS.md#L308-L329)

At x1.0, the domain of the unpaired pool made no detectable difference to full-pair Replica MAE in the comparisons available. Replica-only, mixed Replica and MP3D, and MP3D-only pretraining differed by at most 0.0025 m at seed 0. The pooled versus Replica-only contrast at seed 1 is **UNDECIDED** under the floor rule. The tested pools offer no reliable ranking. The MP3D-only run still uses Replica for supervised training and testing, so the pool comparison addresses the source of the unpaired echoes. [RUNS, verdict 13](../../experiments/devB_acoustic_prior/RUNS.md#L258-L263) · [RUNS, noise-floor re-read](../../experiments/devB_acoustic_prior/RUNS.md#L325-L326)

| Warm-up | Seed | Scratch MAE (m) | Pooled x1.0 MAE (m) | Relative MAE improvement | Source |
|---|---:|---:|---:|---:|---|
| 4 | 0 | 0.2376 | 0.2462 | −3.6% | [RUNS, verdicts 14 and 16](../../experiments/devB_acoustic_prior/RUNS.md#L300) |
| 4 | 1 | 0.2514 | 0.2388 | +5.0% | [RUNS, verdict 16](../../experiments/devB_acoustic_prior/RUNS.md#L301) |
| 8 | 0 | 0.2504 | 0.2399 | +4.2% | [RUNS, verdict 17](../../experiments/devB_acoustic_prior/RUNS.md#L348) |
| 8 | 1 | 0.3156 | 0.2394 | +24.2% | [RUNS, verdict 17](../../experiments/devB_acoustic_prior/RUNS.md#L349) |

At warm-up 4 the effect changes sign and both differences fall below the floor. Each fixed-seed image interval excludes zero, which is why Astra's wording is **“no consistent effect established.”** At warm-up 8, the published schedule, both differences favor pretraining, but only seed 1 clears the floor. The accuracy criterion remains unmet. The warm-up 8 scratch control for seed 0 came from Developer A's fork at a different revision. The trainer audit found the same default code path. [RUNS, verdict 17 and Astra cross-check](../../experiments/devB_acoustic_prior/RUNS.md#L345-L368)

**Stability is suggestive only.** Test MAE spans 0.0086 m across seven pretrained runs and 0.078 m across four scratch runs. The poorest scratch run occurs under the published warm-up. These ranges describe an uneven collection that mixes warm-up schedules and pretraining pools. Each arm contributes a single seed-pair gap at the published warm-up, leaving open whether pretraining reliably reduces the frequency of poor training outcomes. [RUNS, verdict 17](../../experiments/devB_acoustic_prior/RUNS.md#L350-L354) · [RUNS, Astra cross-check](../../experiments/devB_acoustic_prior/RUNS.md#L365-L368)

## Direction cues at this rig

The sensor has four horizontal binaural headings at one position. The ear axes give four distinct azimuths with repeated coverage. This supports circular harmonics of orders zero and one and only the cosine component of order two. The corresponding sine component is aliased. The horizontal layout leaves the vertical Ambisonics component unsampled. The first-order beams are hemisphere-scale, which limits their usefulness for diagnosing errors in where a surface is placed within a panorama. A time-resolved analytic cue could in principle supply finer direction and was tested directly. [NEXT_CONTRIBUTION_SCOUT, rig and harmonic limits](NEXT_CONTRIBUTION_SCOUT.md#L5-L20)

| Cue on range-corrected ground truth | Azimuth-profile correlation | Azimuth peak error |
|---|---:|---:|
| GCC-PHAT interaural time difference | +0.143 | 77° |
| Interaural level difference alone | +0.239 | 62° |

The corrected analytic range–azimuth map is weaker than the level cue the model already receives. The scout supports a negative result for this analytic map on this rig. A learned reader could still extract direction from the echoes. SAGENet provides related context for feeding signal-processing cues into a supervised depth model. [RUNS, scout unit correction](../../experiments/devB_acoustic_prior/RUNS.md#L357) · [NEXT_CONTRIBUTION_SCOUT, corrected cue comparison](NEXT_CONTRIBUTION_SCOUT.md#L26) · [RELATED_WORK, SAGENet](RELATED_WORK.md#L19)

The heading order also permits C4 test-time averaging. Each front is evaluated, the depth predictions are rolled back to a common orientation, and the registered check measures the MAE change. The reductions were 0.0013 m at seed 0 and 0.0030 m at seed 1, both below the registered 0.014 m floor despite measurable disagreement among the rolled predictions. The scope of this result is test-time averaging on the evaluated scratch checkpoints. [RUNS, C4 scout registration and result](../../experiments/devB_acoustic_prior/RUNS.md#L339-L343)

## Limitations

Replica supplies the downstream evidence for most findings. The core accuracy comparison has two seeds and several controls have one. The deterministic MP3D scratch and pretrained pair is pending in the run record. HQ relegated the low-data results to the appendix. The full-pair conclusions therefore apply to the evaluated Replica recipe and rig. [RUNS, verdict 12](../../experiments/devB_acoustic_prior/RUNS.md#L248-L254) · [RUNS, verdict 16](../../experiments/devB_acoustic_prior/RUNS.md#L296-L305) · [RUNS, MP3D queue and HQ decision](../../experiments/devB_acoustic_prior/RUNS.md#L331-L337)
