# Two missing rows of the HEAR360 manuscript (registered 12-15 15:04 KST, Mac date output)

Manuscript: `docs/HEAR360_DIAGNOSTIC_DRAFT.md`; claim table: `paper/CLAIMS.md`. Eval only, stored checkpoints,
no training. Cap 3 GPU-h per row.

## Row 1. Is the diagnosis a property of one model on one dataset?
The draft's central claim (error is placement at 11-90 degrees, not fine arrangement and not the image-wide
depth distribution) rests on OAA checkpoints, Replica, validation. A reviewer asks for other models, the
second dataset and a control first. `diag_score.py` computes the draft's quantities in one pass for all six
benchmark families at 8 observations on Replica test and val and MP3D test, plus two controls: the train-mean
depth map (no audio) and the OAA prediction at the next position of the same scene (wrong echo).

The pattern HOLDS for a checkpoint if all three are true: (a) arrangement inside 11-degree cells <= 10 % of
MAE; (b) substituting the GT depth distribution of the whole image lowers MAE by <= 10 %; (c) the 11-90
degree band is larger than the inside-11 and the 90-degree-to-image bands.
- G1: holds for >= 5 of 6 families on Replica test. G2: same on MP3D test. Met -> the draft may say so for that
  dataset. Not met -> the claim is limited in the draft to the models and dataset where it holds.
- C: if a control also satisfies the pattern, the pattern is not specific to audio models, and the draft has to
  say that the decomposition describes where error sits, not that it identifies an audio-specific bottleneck.

## Row 2. Every stored model was trained with 90 / 270 heading labels swapped. Does it matter?
The data turn the other way from the model's labels (`experiments/sph_20261214/README.md` section 6, `--yaw-flip`
in `train_oaa.py`). The manuscript does not mention it. Stored pairs, same arguments except the flag (checked in
`train_done.json`): Replica r8 `oaa_r8_yawflip` vs `oaa_r8_fin`; MP3D 4-channel `oaa_<mode>_yf` vs `_noyf` for al,
ar, cb, fs, ss, and fr (also batch 4x8 vs 8x4). MP3D mode fb uses headings 0 / 180 only, so both labels are the
same there: that pair is a null control for run-to-run noise.
- H1 (Replica test): a difference is supported if |mean| > 0.014 m, the image CI end nearest zero is beyond
  0.010 m, and all three scenes agree.
- H2 (MP3D test): supported in one direction if >= 5 of the 6 informative modes have that sign and the mean
  exceeds the |fb| null difference. Otherwise "no supported effect".
- If H1 or H2 supports better physical labels, the draft's baseline rows need a decision (stop and report). If
  not, the draft states the label error and this measurement.
- Data-only yaw-sign check repeated on MP3D (`yaw_sign_check_mp3d.py`, CPU).

Not blind: table-level MAEs were already in `compare.json` and were read before this text (Replica 0.2368 label vs
0.2445 physical; MP3D al 0.824 / 0.849, ar 0.829 / 0.812, label / physical), and the 16-image smoke test printed a few
numbers. New here: the pairs without an archive, paired intervals, scene signs, the null pair, all of row 1
beyond OAA val. Gate: mean MAE within 0.002 m of the archive where one exists, else INVALID and exit 3.
Limits: one training seed per family and per pair, non-deterministic runs, different recipes between families;
EchoDiffusion in its own environment at fp32; in-cell matching is an optimistic bound.

## Result of rows 1 and 2 (12-15 15:26 KST; all gates passed; n1 cards 4 and 5, about 0.5 GPU-h in total)

**Row 1.** G1 and G2 met: the pattern holds for 6 of 6 families on Replica test, Replica val and MP3D test. **But C
fires: both controls satisfy it too, on every split.** The train-mean map, which hears nothing, has the same
shape (Replica test: 0.8 % inside 11 deg, 33 % at 11-90 deg, GT image distribution gains -0.1 %), and so has the wrong
echo. The decomposition therefore describes how depth errors of any smooth map are laid out in these rooms. It does
not identify a bottleneck of audio models, and the draft must not use it that way.
Also: on MP3D, giving the model the true image-wide depth distribution makes MAE WORSE for all six families (0.747
-> 0.846 m for OAA). A rank-preserving substitution is not an upper bound on MAE (correct values at wrong places cost
more L1 than hedged values), so "substitution barely helps" does not show that range content is fine.

Post hoc, not registered: error removed relative to the mean map, OAA, by band (inside 11 / 11-45 / 45-90 / 90-image
/ range content): Replica test -58 / 45 / 72 / 64 / 74 %; MP3D test -9 / 26 / 32 / -36 / 50 %. This motivates row 3.

**Row 2.** H1 not met (Replica test: physical labels 0.0077 m worse, CI 0.0056..0.0100, scene signs mixed; below the floor). H2: no
supported effect (gains al -0.025, ar +0.017, cb +0.005, fr +0.009, fs +0.001, ss -0.010; mean -0.0005 m; null pair fb
0.004 m). The swapped labels do not measurably change the accuracy of the generic model, so the draft's baselines
stand with a disclosure. The limit: one seed per pair.
The yaw-sign check does not repeat cleanly on MP3D (n 1200): slots 1 / 3 give +0.09 with the dataset sign, but slots 0 / 2,
where both signs agree, give -0.01, so there the statistic has no positive reference. `side_check.py` looks at this per scene.

## Row 3. Where does audio add skill, by azimuthal order? (registered 12-15 15:28 KST, before any number of it)
Row 1 shows the draft needs a quantity a deaf predictor cannot satisfy. Skill over the train-mean map is 0 for that map by
construction. T-D (12-14) measured it for OAA on Replica val only. Here: six families at 8 channels on Replica test and MP3D
test (`skill_spectrum.py`), plus the wrong echo, plus OAA and BatVision at 2 channels.
- S1 (Replica test) / S2 (MP3D test): a model holds if skill(orders <= 3) > 0, exceeds skill(orders >= 4) by >= 0.10, and the gap is
  >= 0.10 in all 3 Replica scenes / at least 7 of 9 MP3D scenes. Met if >= 5 of 6 families hold AND the wrong echo does not.
- S3: from 2 to 8 channels, skill rises more at orders <= 3 than at >= 4, for OAA and BatVision, on both datasets.
- Met -> this replaces the decomposition as the draft's central measurement. Not met on a dataset -> the claim is limited to
  where it holds. It shows where skill is, not why: low orders may be easier for any predictor that uses the echo.
- Known before: T-D on val; row 1 above on the same checkpoints in another metric. Not blind to the likely direction.

## Result of row 3 (12-15 15:35 KST; gates passed; about 0.2 GPU-h)

| test set, 8 channels | skill orders <= 3 / >= 4 | m = 0 / 1 / 2-3 / 4-7 / 8-15 / 16+ |
|---|---|---|
| Replica OAA | 0.870 / 0.267 | 0.86 / 0.93 / 0.74 / 0.39 / 0.20 / 0.08 |
| Replica EchoDiffusion, BatVision, ViT, ResNet, EchoScan | 0.840 / 0.188, 0.842 / 0.198, 0.819 / 0.130, 0.711 / -0.007, 0.677 / 0.057 | results/readings_row3.json |
| Replica wrong echo | -0.904 / -0.380 | all negative |
| MP3D OAA (published checkpoint) | 0.487 / 0.028 | 0.64 / 0.49 / 0.15 / 0.01 / 0.02 / 0.06 |
| MP3D EchoDiffusion, BatVision, ViT, ResNet, EchoScan | 0.479 / 0.029, 0.373 / -0.001, 0.329 / 0.008, 0.258 / -0.019, 0.213 / 0.008 | same file |
| MP3D wrong echo | -0.219 / -0.041 | none above 0.00 |

S1 and S2 met: 6 of 6 families on both datasets (3 of 3 and 9 of 9 scenes), the wrong echo fails. On MP3D no family has
skill above 0.03 at orders >= 4. **S3 not met:** on MP3D 2 -> 8 channels adds skill at low orders (OAA +0.185 vs +0.011,
BatVision +0.087 vs -0.017), but on Replica OAA gains as much at high orders (+0.072 vs +0.087). So the draft may say
where audio skill is; it may not say that extra headings buy only low orders, nor that the rig explains the cut.

**Heading sign, now exact** (`roll_check.py`): the depth panorama of step k+1 equals that of step k rolled by a quarter turn with the
`--yaw-flip` sign (median difference < 0.00001 m, 600 of 600 pairs, both datasets) and not with the model's labels (0.70 / 0.91 m).
This replaces the weak correlation check. The per-scene check on all samples found no left-right versus front-back difference,
so the odd MP3D value in rows 1-2 was sampling, not mirrored scenes.

## Row 4. Does the MP3D 8-channel reference stand? (registered 12-15 15:42 KST)
The draft quotes the published MP3D 8-channel checkpoint (0.7467 m). Ten stored repeats of its recipe (seeds 0-9, hop 160,
deterministic) have table MAE 0.905-0.998 m (read from their score files before this text). Eval only on stored weights.
- K1: a repeat reads the echo if skill(orders <= 3) >= 0.25 (half the published checkpoint's). Fewer than 5 of 10 -> the draft states
  that the published row is a selected outcome of an unstable recipe, and no MP3D 8-channel ranking is claimed. Seed 0 had
  non-finite gradients from epoch 17 (recorded 10-22); kept and marked.
- K2: MP3D 4-channel seed floor = largest |seed 1 - seed 0| over the stored pairs cb, fb, fs, ss (same arguments but the seed). A
  published margin below it (OAA over EchoDiffusion: 4 ch 0.0079 m, 8 ch 0.0105 m) is not supported by one seed.
- K3, description: the two other stored 8-channel recipes, `oaa_r8_yf` (the 4-channel recipe with physical labels, val 0.811 m, no test
  score on record) and `oaa_r8m_s1_s0`. No training is started from this.

## Row 5. Does the Replica skill table survive retraining? (registered 12-15 16:02 KST)
Row 3 has one checkpoint per family. Stored full-pair OAA retrainings on Replica: `geoF_ctrlw4_det_s0`, `_s1`, `oaa_r8_fe_s0`, `_s1`, `_s2`.
Reading: the S criterion of row 3 (pooled gap >= 0.10, skill <= 3 above 0, all three test scenes) holds for all five -> the Replica
statement does not depend on the selected checkpoint. Otherwise it is limited to the checkpoints where it holds.

## Results of rows 4 and 5 (12-15 16:08 KST; gates passed; about 0.6 GPU-h)
**Row 4.** K1 not met: 2 of 10 repeats reach skill(orders <= 3) >= 0.25 (seeds 6 and 7: 0.332, 0.325; MAE 0.905, 0.925 m); the other eight are at
0.187-0.245 and 0.984-0.998 m. The published checkpoint is at 0.487 and 0.7467 m, 0.158 m better than the best repeat. K2: seed floor
0.0186 m (seed 1 minus seed 0: cb -0.0020, fb -0.0113, fs -0.0186, ss -0.0082 m), above both published margins over EchoDiffusion (0.0079 and
0.0105 m), so neither ranking is supported by one seed. K3: `oaa_r8m_s1_s0` 0.7301 m; **`oaa_r8_yf` 0.7035 m**, skill 0.511 / 0.042.
Post hoc pairs for `oaa_r8_yf` (results/mp3d_r8_yf_pairs_posthoc.json): better than the published checkpoint by 0.0431 m (CI 0.0382..0.0481, 8 of 9
scenes), than EchoDiffusion by 0.0536 m (0.0480..0.0592, 8 of 9 scenes). It also has the lowest validation error of the stored 8-channel OAA runs
compared here (0.811 vs 0.888 m), and its validation curve falls smoothly with no plateau. One seed. It differs from the published
recipe in heading sign, stem stride, token masking, batch and epochs together, so the cause is unknown. Given K1 it may be a lucky draw as well.
**Row 5 met.** All five retrainings satisfy the criterion: MAE 0.238 / 0.256 / 0.267 / 0.283 / 0.329 m, skill <= 3 from 0.871 to 0.772, >= 4 from 0.261 to 0.118.

## Row 6. Baseline seeds on Replica, 8 channels (registered 12-15 16:09 KST)
Claims A1 and B2 compare families with one checkpoint each. BatVision, ViT, ResNet and EchoScan have two more stored seeds each (eval only).
EchoDiffusion has one, so seed 1 is trained with the arguments stored in `eco_r8_fin` (enhanced port, bf16, batch 12, 40 epochs, no early stop),
changing the seed only; best validation checkpoint, as for the published row. Cap 3 GPU-h: stopped after epoch 1 if the projection exceeds it.
- L1: the S criterion of row 3 holds for every stored retraining of the four baselines -> A1 does not depend on the selected seed.
- L2: OAA against EchoDiffusion, matched seeds 0 and 1 (OAA `geoF_ctrlw4_det_s0/_s1`, 0.2377 / 0.2560 m): supported if OAA is better for both seeds and the
  mean difference exceeds 0.0183 m (OAA's own seed gap). Seed 0 is known (0.0223 m). Otherwise the draft and any table must not rank the two.
- Limit: OAA seeds are deterministic, EchoDiffusion's are not; two seeds each.

## Result of row 6, L1 (recorded 12-15 17:19 KST; L2 waits for EchoDiffusion seed 1)
**L1 not met.** BatVision, ViT and ResNet satisfy the criterion in 3 of 3 checkpoints each; EchoScan only in the selected one.

| Replica test, 8 channels | MAE (m), selected / two retrainings | skill <= 3 / >= 4, same order |
|---|---|---|
| BatVision | 0.273 / 0.270 / 0.272 | all three hold |
| ViT | 0.286 / 0.293 / 0.279 | all three hold |
| ResNet | 0.376 / 0.393 / 0.362 | all three hold |
| EchoScan | 0.340 / 0.352 / 0.356 | 0.677 / 0.057 holds; 0.614 / 0.036 and 0.574 / -0.029 fail |

The two EchoScan failures come from one scene, apartment_2: skill <= 3 is -0.231 and -0.401 there, about equal to its skill >= 4 (-0.244, -0.396),
so the model is worse than the mean map at every scale. The selected checkpoint is barely above zero in that scene (0.034). The pooled gaps and the
other two scenes (gaps 0.59 to 0.88) satisfy the criterion. By the registration, A1 on Replica is limited: it does not depend on the selected seed
for OAA, BatVision, ViT and ResNet; for EchoScan it does. The per-scene reading was made after seeing the failure.

## Result of row 6, L2 (recorded 12-15 18:28 KST; training 16:13 to about 18:26, about 2.2 GPU-h)
**L2 not met: the Replica ranking of OAA over EchoDiffusion is not supported.**

| seed | OAA / EchoDiffusion test MAE (m) | OAA gain (m, image-bootstrap 95% CI) | per scene: apartment_2 / frl_apartment_5 / office_4 |
|---|---|---|---|
| 0 | 0.2377 / 0.2600 | +0.0222 (0.0187..0.0261) | +0.050 / -0.026 / +0.042 |
| 1 | 0.2560 / 0.2593 | +0.0033 (-0.0007..0.0072) | +0.036 / -0.051 / +0.025 |

OAA is better for both seeds, but the mean gain 0.0128 m is below the registered 0.0183 m. EchoDiffusion is better in frl_apartment_5 for both
seeds. The two EchoDiffusion seeds are 0.0007 m apart. Both satisfy the S criterion (seed 1: 0.845 / 0.209).
The first start of seed 1 crashed before training (torch 1.13 has no bf16 upsampling); the run used a torch 2.8 environment. The result says the
difference is unresolved with two seeds, not that the models are equal.

## Row 9. Does the MP3D skill statement survive retraining? (registered 12-15 19:23 KST; no GPU)
A1 rests on one checkpoint per family on MP3D. The ten stored OAA repeats of row 4 have their band energies on file, but the S criterion was not applied to them.
- Reading: the S criterion of row 3 (pooled skill <= 3 above 0, pooled gap >= 0.10, gap >= 0.10 in at least 7 of 9 scenes). Met if at least 8 of the 10
  repeats hold -> the MP3D statement for OAA does not depend on the selected checkpoint. Otherwise it is limited to the count found.
- Known before: pooled skill <= 3 of the repeats (0.187 to 0.332, row 4), so a pass on the pooled part is likely; the per-scene count is not known.
- Limit: OAA only. No other family has a second stored 8-channel seed on MP3D.

## Result of row 9 (recorded 12-15 19:24 KST; no GPU)
**Met: 10 of 10 repeats hold.** Skill <= 3 is 0.187 to 0.332 and skill >= 4 is -0.001 to 0.019. Seven repeats have the gap in 9 of 9 scenes; seeds 0, 1 and 3 have
it in 7 of 9, exactly the minimum. Seed 0 had non-finite gradients (row 4) and is kept; without it the count is 9 of 9. So the MP3D statement for OAA
does not depend on the selected checkpoint, although the size of the skill does (0.487 for the published one). `results/readings_row9.json`.

## Row 10. Baseline seeds on MP3D, 8 channels (registered 12-15 19:24 KST, before the runs)
Row 6 showed that the skill statement can depend on the seed (EchoScan, Replica). On MP3D no baseline has a second 8-channel seed. Seed 1 is trained for
EchoScan (weakest skill, 0.213) and BatVision (strongest baseline outside EchoDiffusion, 0.373), with the arguments stored in `es_r8_fin` and
`bat_r8_fin` and only the seed changed; best validation checkpoint. By file times about 1.7 and 2.1 GPU-h. Training is cut at 2 h 50 min per card; a cut run is INVALID.
- L3: the S criterion of row 3 for MP3D (pooled skill <= 3 above 0, pooled gap >= 0.10, gap in at least 7 of 9 scenes) holds for both -> A1 on MP3D
  survives retraining for OAA, BatVision and EchoScan. A family that fails is named in the draft as seed-dependent, as in row 6.
- Description only: test MAE gap between seeds. Not started: ViT and ResNet (about 2.8 and 1.8 GPU-h) and EchoDiffusion (about 10 GPU-h, above the row limit).
- Limit: one extra seed each; training code is the current repository version, not recorded for the stored runs.

## Result of row 10 (recorded 12-15 21:04 KST; 19:24 to 20:36 and 21:01, about 2.8 GPU-h with scoring; both runs finished 40 epochs)
**L3 met: both seed-1 runs hold.**

| MP3D test, 8 channels | MAE (m), stored seed 0 / seed 1 | skill <= 3 / >= 4, seed 0 | seed 1 | scenes with the gap, seed 0 / 1 |
|---|---|---|---|---|
| BatVision | 0.8318 / 0.8017 | 0.373 / -0.001 | 0.415 / 0.015 | 9 / 9 of 9 |
| EchoScan | 1.0029 / 0.9946 | 0.213 / 0.008 | 0.191 / 0.008 | 9 / 8 of 9 |

So A1 on MP3D survives retraining for OAA (row 9), BatVision and EchoScan. EchoScan, which fails on Replica in two of three checkpoints, passes here.
Description: the two BatVision seeds differ by 0.0301 m, more than the 0.0186 m floor measured at 4 channels, so 0.0186 m should not be used as the
floor at 8 channels. The stored runs' code version is not recorded, so part of the gap may not be seed noise.
ViT and ResNet seed 1 are not trained: their stored checkpoints have the gap in 9 of 9 scenes with a smallest scene gap of 0.23 and 0.17, above that of
EchoScan (0.14), which held. This is a judgement, not a measurement; the draft says these families have one MP3D checkpoint.
