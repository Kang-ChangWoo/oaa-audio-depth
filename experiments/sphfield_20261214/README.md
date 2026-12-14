# Delay-indexed spherical echo field (HEAR360 B, design + first test)

> **Status (12-14 18:43 KST, review R1218-4): first test T1 closed, with a limit.** What is closed is the delay-indexed spherical read **on a frozen encoder that was trained with wrong heading labels (90 / 270 swapped)**. The case where the encoder too is trained with physical headings was not tested, and this must not be cited as a negative result on spherical reads in general. Reopening condition: if a reference model with physical heading labels is trained for another reason, rerun only G vs Fphys on that checkpoint (about 2 GPU-h). No retraining is done for this (HQ decision 12-14 18:43 KST: encoder about 8 GPU-h plus the two reads, about 10 GPU-h, and still only a frozen-token test). Correcting the read alone recovered 0.017 m of the 0.040 m deficit; that is not evidence that retraining would fail.

Registered 2026-12-14 (time in the commit), before any result exists. Input stays the binaural
8-channel echo (one ear pair at 4 headings). Ambisonics is NOT an input and NOT a training target here.
The Ambisonic-input runs of `experiments/ambi_20261213/` are kept only as motivation and as an upper
reference (a directional input reaches test 0.2101 m with a plain reader); they are not a contribution.

Division with the sibling session: that session owns how spherical-basis coefficients are formed and
which of them the rig observes (parts A and D). This document owns what is done with a directional
field once it exists: a continuous read in direction (B) and the tie between echo delay and depth (C).

## What the reference model cannot express (read from `model/oaa.py`)

1. Each ray query reads all 8 x 512 echo tokens through ONE softmax. Softmax weights are positive and sum
   to one, so across the 8 observations the read is a convex mixture; a signed directional combination
   (what a spherical-harmonic read-out is) cannot be formed at the read.
2. Geometry enters as one scalar per (ray, observation, head). It cannot select tokens along the time
   axis, although the token time axis IS the range axis (32 columns over 10 m, 0.3125 m per column).
3. The depth value is regressed from the mixed feature; nothing ties the predicted range to the delay
   the feature was read at.

## Design (one module, replaces the ray read)

Tokens after fusion: x[i, f, k] for observation i (yaw psi_i, ear e_i), frequency row f (16), time column
k (32), delay tau_k <-> range r_k = c tau_k / 2.

- B, continuous directional read. For any unit direction d (not tied to a grid):
  `F(d, k) = sum_i sum_f w(d; i, f) x[i, f, k]`, with
  `w(d; i, f) = sum_{l<=L, m} a[e_i, f, l, m] Y_lm(R(psi_i)^T d)`.
  `a` are learned directivity coefficients of the EAR (per ear, per frequency row), shared by the four
  headings through the rotation: the rig symmetry is built in, the weights are signed, and the read is
  defined for every d. The time column is kept: F is a range x direction volume of features.
- C, delay-indexed depth. For each d a small network shared by all rays runs along k (1-D over range, with
  the range value r_k as its coordinate) and gives a distribution p(k | d). Depth = sum_k p r_k + a bounded
  in-bin offset. The feature handed to the decoder is `sum_k p(k | d) F(d, k)`: the decoder gets the
  feature read at the delay the range head chose. Depth hypothesis and read delay are the same variable.

## Nearest prior work and the difference (checked 2026-12-14; reading depth marked)

- AVR, acoustic volume rendering (Lan et al., NeurIPS 2024) [paper + code read]: delays signals by
  distance / c and integrates over directions, but as a per-scene forward renderer with known poses; no
  depth is estimated, no cross-scene inference.
- Learned feature embeddings for non-line-of-sight imaging (Chen et al., SIGGRAPH Asia 2020) [code read]:
  learned features pushed through a fixed physical backprojection into a volume, then depth. Same idea of
  "features + delay geometry", but optical, with a dense confocal scan; no directional field has to be
  inferred from two sensors.
- Echo depth: Zhu et al. (arXiv 2207.01136, same 4-heading binaural rig) [paper read] and Yun et al.
  (ICCV 2023) [paper read] use generic encoders/decoders; no range x direction volume was found in any
  echo-depth paper (about 15 searches: "not found", not "proven absent").
- Expected objection: delay-and-read is learned delay-and-sum / a plane-sweep cost volume. The claim would
  have to be the combination for a two-sensor rotating rig and a measured gain, not the operator alone.

## Difference from our closed or tried items

- `--geo-basis sh4` (neutral): spherical harmonics only as an encoding of the ray direction fed to the
  scalar attention bias. Here the basis forms the signed read weights themselves.
- E139 range bins on the query, `--tof-value-code`, `--tof-tau-inject`: a range or arrival-time scalar is
  added to the query or to the read-out of the same global softmax; the read is still a convex mixture and
  the time axis is pooled. Here the time axis is kept as the range axis of a volume.
- "Echo energy profile read as depth" and "heading profile as range support" (closed): model-free energy.
  Here learned features, and the range head is trained with depth.
- Inter-channel phase planes, relative-pose inter-observation attention (closed): input cue / pose code
  between observations. Not used here.

## First test T1: frozen-token read-out comparison (<= 4 GPU-h in total, seed 0)

A full training of the reference recipe costs about 8 GPU-h per arm, so the first test trains only the
read-out on the frozen encoder + fusion stack of the existing reference checkpoint `geoF_ctrlw4_det_s0`
(binaural, test 0.2377 m end to end). All arms: same frozen tokens, same decoder architecture trained
from scratch, same optimiser, same number of steps, seed 0, parameter counts within 2 %.

| arm | read-out |
|---|---|
| G | generic: the reference ray read (softmax cross-attention + ray blocks), re-initialised |
| F | the module above, L = 2 |
| F-tshuf | F with one fixed random permutation of the 32 time columns before the range head (the range coordinate stays in order): breaks delay <-> depth |
| F-brand | F with Y_lm(d) replaced by a fixed random smooth-free basis of the same size (independent Gaussian values per ray and index): breaks the spherical direction read, keeps capacity |

Also reported, not arms: the end-to-end reference (0.2377 / 0.2560 m), and F evaluated with rays shifted
by half a grid cell at test time without retraining (continuity of the read; description only).

Schedule: equal for all arms, fixed before any validation number from a timing run of 200 steps: the
largest number of epochs for which one arm stays <= 0.9 GPU-h. No model selection: last weights.
Metric and rule as in `experiments/ambi_20261213/README.md` (per-image cos-latitude x mask MAE; a
difference counts if > 0.014 m on test, image-bootstrap CI lower end > 0.010 m, all three test scenes agree).

Readings, fixed now:
- R1: F better than G by the rule -> the structured read helps at equal frozen evidence. Next step would
  be end-to-end training (about 16 GPU-h for a pair; reported for approval first).
- R2: F better than F-tshuf by the rule -> the gain is from the delay <-> depth tie.
- R3: F better than F-brand by the rule -> the gain is from the spherical direction read.
- R1 not met -> this form is closed: "no supported gain from a delay-indexed spherical read on frozen
  reference tokens". R1 met but R2 and R3 both not met -> the gain is capacity/optimisation, not the idea.
- Per-scene numbers and the val 11-90 degree placement part are reported for every arm.

Limits written now: frozen tokens were trained for the generic read, which favours G; one seed; one
dataset; the L = 2 choice is not tuned (order is the sibling's variable); a positive result here is a
licence for the end-to-end test, not a result about the final model.

## Amendment 1 (12-14 12:53 KST, Mac date output; before any trained read-out was scored)

Found in review of the implementation, no validation or test number of a trained read-out exists yet.
- Units: the echo delay gives RANGE, the stored target is cubemap z-depth (z = range x max|ray
  component|). All F arms multiply the delay-indexed range by this fixed per-pixel factor before the loss.
  Without it the registered tie "depth hypothesis = read delay" would be off by up to 42 %.
- How the final depth is formed in the F arms (the registration left this open): bilinear upsampling of
  the per-ray range expectation + in-bin offset, plus a decoder residual bounded so that the total
  correction stays within half a range bin (0.156 m). Measured on val depth only (no model): a 16 x 32
  mean-pooled depth map upsampled this way leaves 0.117 m, and 0.003 m once a half-bin residual is
  allowed, so the bound does not cap the arm.
- Schedule from the timing run (200 steps, no metric computed): 0.653 s/step (G), 0.664 s/step (F),
  batch 12, 400 steps per epoch -> 11 epochs for every arm (0.86 GPU-h including scoring).
- Reference gate: the frozen-token wrapper reproduces the stored reference test mean (0.237739 m,
  difference 5e-7 m). Read-out parameters: G 4,386,601; F, F-tshuf, F-brand 4,386,639.
- The 0.2560 m in the arm table is the reference's seed 1; the frozen checkpoint is seed 0 (0.2377 m).

> **Status changed 12-14 15:05 KST: the 'closed' verdict below is ON HOLD because of a heading-convention error in arm F (see Amendment 2 at the end). The numbers below are kept as measured.**
>
> **Status 12-14 16:08 KST: hold resolved. Arm Fphys (physical headings) also does not meet R1, so this form is closed by the registered rule (see 'Fphys result' at the end).**

## T1 result (seed 0, recorded 12-14 14:53 KST, Mac date output)

All four arms ran the registered 4,400 steps (11 epochs, last weights); scored by `score_readout.py`,
files `results/pair_*.json`. Card time about 3.3 GPU-h including scoring.

| arm | test MAE (m) | test scenes apartment_2 / frl_apartment_5 / office_4 | val MAE (m) | val 11-90 deg placement part (m) |
|---|---|---|---|---|
| G (generic read, re-initialised) | 0.2437 | 0.2915 / 0.2463 / 0.1932 | 0.2757 | 0.1095 |
| F (delay-indexed spherical read) | 0.2833 | 0.2864 / 0.3670 / 0.1966 | 0.3064 | 0.1172 |
| F-tshuf (time columns permuted) | 0.3117 | 0.3240 / 0.3654 / 0.2458 | 0.3447 | 0.1299 |
| F-brand (random direction basis) | 0.3525 | 0.3311 / 0.4703 / 0.2562 | 0.3695 | 0.1442 |
| reference end to end (not an arm) | 0.2377 | | 0.2652 | |

Readings:
- R1 (F better than G): **not met; F is worse** by 0.0397 m on test (CI 0.0344..0.0450). Two scenes are
  ties (+0.0051, -0.0034 m), frl_apartment_5 is 0.1207 m worse; val shows the same pattern
  (frl_apartment_4 0.1102 m worse). By the registered rule this form is **closed**: no supported gain from
  a delay-indexed spherical read on frozen reference tokens.
- R2 (F vs F-tshuf): not met by the rule. Mean +0.0284 m for F (CI 0.0246..0.0320) but frl_apartment_5 is
  -0.0016 m.
- R3 (F vs F-brand): met, +0.0692 m (CI 0.0660..0.0724), all scenes. Read only as "inside the F module the
  spherical direction basis matters"; with R1 not met it is not a gain over the reference read.
- Half-cell-shifted rays, F, no retraining: 0.2854 m vs 0.2833 m (description: the read is continuous in
  direction to within 0.002 m).
- G re-trained on frozen tokens reaches 0.2437 m against 0.2377 m end to end, so the frozen-token
  protocol costs the generic read little.

Not established: why the loss concentrates in the two frl_apartment scenes (these scenes have the lowest
share of valid pixels, 64 % on val; not tested). Limits as registered (frozen tokens favour G, one seed,
L = 2, half-bin residual). No further arm is opened from this result.

## Amendment 2 (12-14 15:05 KST, Mac date output): heading-convention error in arm F; arm Fphys registered

Found by the sibling session and checked here before acting:
- Code: `train_oaa.py` (`--yaw-flip` note) states that the dataset turns the other way than the model's
  pose labels; the reference checkpoint was trained with `yaw_flip = False` (its manifest), labels
  slots as 0 / 90 / 180 / 270 degrees.
- Data: in the ERP convention the four slots are physically at 0 / 270 / 180 / 90 degrees
  (`experiments/ambi_20261213/results/ssyn_gate.json`, heading order tied to the depth-validated
  Ambisonic convention; on the val scenes the physical order beats the reversed one by 0.118 in
  spectrogram correlation and the interaural level difference changes sign at the 90 / 270 slots). The
  sibling's independent check (`experiments/sph_20261214/results/yaw_sign_check.json`) agrees.
- Consequence: arm F shares one ear pattern across headings through the rotation and used the LABEL yaws,
  so at the 90 / 270 slots the pattern was tied in 180 degrees turned. The generic read G learns its
  labels and is not affected the same way. The T1 readings for F, F-tshuf and F-brand were therefore
  measured with a wrong rig symmetry. They are kept, not deleted, and marked as such.

Arm `Fphys` (one run, seed 0, 11 epochs, about 1 GPU-h, approved by HQ): identical to F except that the
spherical read uses the physical yaws (label yaws negated). The frozen encoder keeps the labels it was
trained with (it cannot be changed without retraining the reference). Same initial values, schedule,
parameter count, scoring.

Reading, unchanged from the registration: R1 = Fphys better than G by the rule (test difference
> 0.014 m, image CI lower end > 0.010 m, three test scenes agree). Met -> end-to-end test is the next
step (reported for approval). Not met -> this form is closed. Also reported: Fphys vs F. The shuffled
controls are not rerun (budget); R2 / R3 stay as measured under the label convention and are not
re-read for Fphys.

## Fphys result (seed 0, recorded 12-14 16:08 KST, Mac date output)

Run `sphT1_Fphys_s0`, 4,400 steps (11 epochs, last weights), 4,386,639 parameters, 0.66 s/step, about
0.9 GPU-h with scoring. Files `results/pair_G__Fphys.json`, `results/pair_F__Fphys.json`. Reference gate
passed again (0.237739 m).

| arm | test MAE (m) | test scenes apartment_2 / frl_apartment_5 / office_4 | val MAE (m) | val 11-90 deg placement part (m) |
|---|---|---|---|---|
| G (generic read) | 0.2437 | 0.2915 / 0.2463 / 0.1932 | 0.2757 | 0.1095 |
| F (label headings, wrong at 90 / 270) | 0.2833 | 0.2864 / 0.3670 / 0.1966 | 0.3064 | 0.1172 |
| Fphys (physical headings) | 0.2659 | 0.2842 / 0.3281 / 0.1855 | 0.2834 | 0.1064 |

Readings:
- R1 (Fphys better than G, rule unchanged): **not met; Fphys is worse** by 0.0223 m on test
  (CI 0.0189..0.0257). apartment_2 +0.0073 m and office_4 +0.0077 m for Fphys (both inside the 0.014 m
  floor), frl_apartment_5 0.0818 m worse. Val: 0.0077 m worse overall (CI 0.0032..0.0122);
  apartment_1 +0.0092, office_3 +0.0467 for Fphys, frl_apartment_4 0.0790 m worse. By the registered
  rule **this form is closed**; no end-to-end test is requested.
  Limit of this verdict (added 12-14 18:43 KST, review R1218-4; the sentence above is kept as written):
  What is closed is the delay-indexed spherical read **on a frozen encoder that was trained with wrong heading labels (90 / 270 swapped)**. The case where the encoder too is trained with physical headings was not tested, and this must not be cited as a negative result on spherical reads in general.
  Reopening condition: if a reference model with physical heading labels is trained for another reason, rerun only G vs Fphys on that checkpoint (about 2 GPU-h). No retraining is done for this (HQ decision 12-14 18:43 KST: encoder about 8 GPU-h plus the two reads, about 10 GPU-h, and still only a frozen-token test). Correcting the read alone recovered 0.017 m of the 0.040 m deficit; that is not evidence that retraining would fail.
- Fphys vs F (reported, not a registered reading): Fphys better by 0.0174 m on test
  (CI 0.0144..0.0205), all three test scenes (+0.0023 / +0.0388 / +0.0111); val +0.0229 m
  (CI 0.0202..0.0257; apartment_1 -0.0027). So the heading error did cost arm F, about 0.017 m, but
  correcting it recovers less than half of the 0.040 m deficit to G.
- Half-cell-shifted rays, Fphys: 0.2690 m vs 0.2659 m.

Not established: why the loss sits in the frl_apartment scenes (0.08 m in both splits, both heading
conventions) while the other four scenes are ties or small gains. The frozen encoder still carries the
label convention it was trained with; whether an encoder trained with physical headings would change
the reading is not tested here (needs a retrained reference, about 8 GPU-h, not requested). One seed.
The shuffled controls were not rerun for Fphys.
