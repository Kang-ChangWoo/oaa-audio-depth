# sph_20261214 — spherical-basis coefficients for binaural echo depth: what the rig observes (A + D)

Handover session, 2026-12-14. Input stays the binaural 8-channel echo (one ear pair at 4 headings).
Ambisonics is **not** an input and **not** a training target. The order-5 Ambisonic responses rendered at
the same poses are used once, on CPU, as a measuring instrument for the ears' directional response.
Division with the sibling session (`experiments/sphfield_20261214/`): this folder owns **how
spherical-basis coefficients are formed and which of them the rig observes** (A, D); the sibling owns the
continuous directional read and the delay-depth tie (B, C).

## 1. Measured: which field components do the 8 channels observe (`observability.py`, CPU, done)

Method. Per frequency, ear signal at heading k = sum_n G_n a_n(head frame k) + direct term, with a_n the
order-5 SH coefficients of the incoming field. G (the ear's directional response in SH) is fitted on the
12 train scenes by instrumental-variable least squares (regressor: the Ambisonic render of that heading;
instrument: the independent render of the next heading at the same position, so ray-tracing noise does
not shrink the fit). Energies are cross-products of two fits on disjoint scene halves (noise-unbiased).
The four headings give the 8 x 36 observation matrix M = [G^T R_z(k 90 deg)]. Shares below are shares of
the **ear signal** (each field coefficient weighted by its measured energy), which does not depend on the
SN3D / N3D assumption. Result file: `results/observability.json`; fitted response: `results/ear_response_sh.npz`.

Validity. On the 3 val scenes the order-5 linear model explains 0.69-0.77 of the ear signal at 0.5-4 kHz
(render-to-render coherence, the ceiling, is 0.60-0.88), 0.51 at 4-8 kHz, and 0.22 or less above 8 kHz
(the ear response exceeds order 5 there, or the fit is noise-limited). Numbers are quoted for 0.5-8 kHz.

| finding (0.5-8 kHz bands) | value |
|---|---|
| independent signal dimensions in the 8 channels | **about 4**: eigenvalues 1, 0.37-0.79, 0.35-0.77, 0.17-0.48, then <= 0.04, <= 0.03, ~0, ~0 |
| share by azimuthal order abs(m) = 0 / 1 / 2 / 3 / >= 4 | 0.33-0.50 / 0.30-0.43 / 0.09-0.19 / 0.08-0.09 / **<= 0.015** |
| share from field degree >= 2 | 0.30-0.36 (an order-1 model explains only 0.25-0.34 of the signal, order 3: 0.49-0.67) |
| up-down antisymmetric part: share of ear signal vs share of field energy | 0.15-0.22 vs 0.36-0.40 |
| abs(m) = 1: cosine vs sine | identical (rig symmetry); abs(m) = 2: both present, neither clean |

Reading. Four headings of two ears do not give eight independent directional measurements; they give
about four per time-frequency bin: one omni-like, two horizontal dipole-like, one weaker mixture. Each
is a fixed mixture over degrees (the ear pattern), so degrees >= 2 enter the signal (a third of it) but
cannot be separated from the low ones. Azimuthal orders >= 4 are absent. The vertical-antisymmetric part
is carried at about half its share of the field, not zero. This replaces the analytic statement in
`docs/HEAR360_DIAGNOSTIC_DRAFT.md` ("first-order circular harmonics and the second-order cosine; vertical
unsampled") with a measurement: the count of about four matches; "vertical unsampled" is too strong.
Limits: simulated ears of this renderer; linear model of the complex spectrum while the network sees
magnitudes; order 5 only; one dataset.

## 2. Nearest prior work and the difference (survey pass 2026-12-14; code read where a repo is named)

- Echo-to-depth: BatVision (repo read), Beyond Image to Depth (Parida et al., CVPR 2021; repo read),
  Zhu et al. arXiv 2207.01136 (same 4-heading binaural rig; no code), Yun et al. ICCV 2023 (DAPS; repo has
  data tools only), PANO-ECHO (repo read). None contains a spherical-harmonic or Ambisonic component.
- Ambisonics for geometry: Poschadel et al., AES 2021: HOA **input** -> three room dimensions. Not dense
  depth, SH is the input.
- Two ears -> SH signal: Bin2Ambi (arXiv 2026, no code) predicts first-order Ambisonics from binaural plus
  head rotation; neural Ambisonic encoders for small arrays (Heikkinen et al.). SH is the **output signal**;
  no analysis of which components two ears observe; no geometry.
- SH coefficients as a latent read at a direction: 3D Gaussian Splatting / Plenoxels (repos read), UniK3D
  (repo read: predicts degree-3 SH coefficients, read-out gives camera rays), HUSH (CVPR 2025, repo read:
  SH coefficients gate attention queries for panoramic depth from RGB, where everything is observed),
  Neural Acoustic Multipole Splatting (arXiv 2025, no code: SH per multipole for per-scene RIR synthesis).
- Observed vs inferred: Ramamoorthi and Hanrahan 2001 (a Lambertian surface passes only 9 lighting
  coefficients: the canonical "which orders are observable" result); null-space / range-space networks
  (Schwab et al. 2018; Chen and Davies ECCV 2020, repo; DDNM ICLR 2023, repo): the measured part is fixed
  by the operator and only the null space is learned.
- Not found in this pass (not proof of absence): an SH coefficient latent for audio-to-depth; a measured
  observability analysis of a rotating ear pair combined with a learned null-space part.
- Objections to expect: "an SH latent is a band-limited decoder / positional encoding" (controls in the
  literature: equal-size learned or Fourier basis, degree sweep; OmniPoint reports a non-SH form beating
  UniK3D's SH); "latent coefficient (l, m) need not correspond to field coefficient (l, m) after a
  non-linear encoder"; "SH cannot represent depth edges".
- Venues not re-confirmed in this pass are listed in the session report, not asserted here.

## 3. Design (one page): observed block and inferred block

The reference model gives each of the 8 channels its own tokens and lets attention mix them freely; the
ray latent has no notion of which angular content was measured. Proposed coefficient former:

1. **Rig transform (exact, no parameters).** The 8 token maps x[heading k, ear e] are turned into 8
   harmonic token maps by the rig's own symmetry group: a 4-point Fourier transform over headings
   (azimuthal order modulo 4) and sum / difference over ears (even / odd under left-right mirror).
2. **Observed block.** Section 1 says four of these combinations carry the signal. They become the
   observed coefficient tokens (omni-like, two dipole-like, one mixture), each kept per frequency row
   and time column, i.e. per range shell: c_obs(f, t). The other four rig combinations (<= 4 % of the
   signal) are passed to step 3 as weak evidence, not as coefficients.
3. **Inferred block.** A network predicts the remaining coefficients up to order L from the observed
   ones, with a per-coefficient variance: c_inf, s_inf = P(c_obs). This is where a scene prior lives.
   Nothing measured is overwritten (range / null-space construction).
4. **Hand-over.** The coefficient set (c_obs, c_inf, s_inf) is what the sibling's read consumes:
   F(d, t) = sum_lm c_lm(t) Y_lm(d), with inferred orders attenuated by their variance.

What would count as the contribution: the measured observability of a rotating ear pair, a latent whose
blocks are tied to it, and evidence that the split matters (controls: equal-size generic latent with no
block structure; the labels "observed" / "inferred" swapped; the inferred block zeroed; order L swept).
Positional encoding of the ray direction alone is not claimed.

Difference from closed items (FAILED_DIRECTIONS): inter-channel phase planes added an input cue per
channel; this adds no input. Relative-pose inter-observation attention gave attention a pose code and
left the mixing free; here the mixing across headings is the fixed group transform. "Energy profile read
as depth" was a model-free energy reading; no energy is read as depth here. Cyclic (C4) test-time
averaging of predictions is not used either: the transform is inside the encoder.

## 4. Registered test T-D (written before any number of it): does observability show in the error?

Question that decides where to build: is the reference model's remaining depth error in azimuthal
orders the rig carries (then the read of observed content is the lever, the sibling's B / C), or in
orders it does not carry (then the inferred block, a prior, is the lever)?

`azimuth_spectrum.py`, eval only, reference checkpoints `geoF_ctrlw4_det_s0` / `_s1`, Replica off3
**val** (1,200 images), a few GPU minutes. Error maps (prediction - GT, metres, zero where invalid) are
expanded in azimuth per row; band energies are cos-latitude weighted and sum to the weighted mean
squared error. Bands: m = 0, 1, 2-3 (carried by the rig), 4-7, 8-15, 16+ (not carried). Skill = 1 -
energy / energy of the train mean depth map in the same band. Also: the parts symmetric / antisymmetric
under up-down mirroring. References, no rule: the saved learned prior fed GT sector means (knows the
layout up to 8 sectors exactly), and a wrong-position control (prediction of the next position).
Gates (enforced, INVALID + exit 3): audio mean reproduces the archive within 0.001 m; saved prior
reproduces its stored score within 0.001 m.

Readings, fixed now:
- R1: skill(orders <= 3) - skill(orders >= 4) >= 0.10 on both seeds and in all three val scenes -> the
  model's skill follows the rig's angular observability.
- R2: share of the model's error energy in orders >= 4, pooled over val, on both seeds: >= 0.50 -> most
  of the remaining error is in orders the rig does not carry (inferred block is the lever); < 0.50 ->
  observable orders dominate (the read is the lever). Reported either way; this is the design decision.
- R3: skill(up-down symmetric) - skill(antisymmetric) >= 0.10 on both seeds and all three scenes -> the
  under-observed vertical part shows in the error.
- Limits: squared-error energy, not the table MAE; azimuthal order of the depth map is not the same
  object as azimuthal order of the sound field (range comes from time, so some high-order depth structure
  can be recovered from low-order moments per range shell); val only, three scenes; no training, so this
  decides where to build, not whether the design works. A trained comparison of the coefficient former
  (with the controls of section 3) is not registered yet: one arm of the reference recipe costs about
  8 GPU-h, above this session's 4 GPU-h first-test limit, and the sibling's frozen-token test T1 already
  spends its 4 GPU-h on the read with a random-basis control.

## 5. T-D result (2026-12-14, `results/azimuth_spectrum_val.json`, status VALID, gates passed)

Run on node B card 4, about 2 minutes, after the registration commit `bdd944e`.

| val, pooled | error share m=0 / 1 / 2-3 / 4-7 / 8-15 / 16+ | skill m=0 / 1 / 2-3 / 4-7 / 8-15 / 16+ | skill orders <= 3 / >= 4 |
|---|---|---|---|
| audio, seed 0 | 0.084 / 0.148 / **0.314** / 0.207 / 0.122 / 0.124 | 0.839 / 0.926 / 0.623 / 0.341 / 0.100 / 0.102 | 0.837 / 0.229 |
| audio, seed 1 | 0.078 / 0.169 / **0.322** / 0.207 / 0.113 / 0.110 | 0.830 / 0.904 / 0.561 / 0.254 / 0.051 / 0.101 | 0.808 / 0.171 |
| learned prior fed GT sector means (reference) | 0.055 / 0.081 / 0.142 / 0.356 / 0.172 / 0.194 | 0.936 / 0.975 / 0.895 / 0.303 / 0.217 / 0.135 | 0.949 / 0.244 |
| wrong-position control (seed 0) | - | all negative (-0.15 to -0.91) | -0.730 / -0.340 |

- **R1 met.** skill(orders <= 3) - skill(orders >= 4) = 0.608 (seed 0) and 0.637 (seed 1); by scene
  0.682 / 0.523 / 0.749 and 0.659 / 0.580 / 0.795 (apartment_1 / frl_apartment_4 / office_3).
- **R2: 0.454 (seed 0) and 0.430 (seed 1), below 0.50 -> by the rule, observable orders dominate; the
  read of observed content is the lever.** By scene the share is 0.489 / 0.597 / 0.310 and 0.446 / 0.585 /
  0.296: frl_apartment_4 alone is above one half.
- **R3 met, barely in one scene.** skill(symmetric) - skill(antisymmetric) = 0.147 / 0.133 pooled; by
  scene 0.486 / 0.1005 / 0.193 and 0.438 / 0.1003 / 0.179 against the 0.10 line.
- Reading. The largest single block of the remaining error is azimuthal order 2-3 (about 32 % of the
  error energy), where the audio model's skill is 0.56-0.62 while a prior that is told the 8-sector layout
  reaches 0.90. Those are the orders the rig carries only weakly (section 1: abs(m) = 2 is 9-19 % and
  abs(m) = 3 is 8-9 % of the ear signal, inside the fourth, weakest observed dimension). At orders >= 4 the
  audio model (0.17-0.23) is level with that prior (0.24): there the audio adds nothing over a layout
  prior, as the rig measurement predicts. Orders 0-1 are read well (0.83-0.93).
- Consequence for the design. The first thing to build is not the inferred block but a better read of
  the weakly observed orders 2-3 (the fourth rig combination and the two discarded ones), per range
  shell: that is the junction of this folder's observed block and the sibling's read. The inferred block
  has measured headroom only where a layout prior already helps (frl_apartment_4).
- Limits as registered: squared-error energy, not the table MAE; val only; three scenes; no training.

## 6. Extra arm F-meas for the sibling's frozen-token test T1 (registered 12-14 14:33 KST, Mac date output; before any score of it)

Approved by HQ on 12-14 as one extra arm (about 1 GPU-h), registered separately; the sibling's four arms
(G, F, F-tshuf, F-brand in `experiments/sphfield_20261214`) are not changed or rerun.

What it is (`fmeas.py`): arm F with the ear's directional coefficients NOT learned. For each ear and each
of the 16 token frequency rows (1.5 kHz per row) the coefficients are the degree <= 2 part of the measured
directional POWER response `mean_f |sum_n G_n(f) Y_n(d)|^2` from section 1 (`results/ear_response_sh.npz`),
normalised to sphere mean 1 and scaled once so that their RMS equals the standard deviation F starts from.
The read `F(d, k) = sum_i sum_f P_ear(i)(f, R_i^T d) x[i, f, k]` is then the adjoint (back-projection) of
the measured energy observation model. Everything else is arm F: same frozen tokens, same range head and
decoder with the same initial weights (same RNG draws), optimiser, 11 epochs of 400 steps, batch 12, seed 0,
last weights, same scorer. Trainable parameters 4,386,351 (F: 4,386,639; the 288 coefficients are fixed).

Heading orientation, found while building the arm (reported to the sibling and HQ): the model's pose labels
put heading slot o at ERP azimuth +o * 90 deg; the dataset turns the other way (slot o looks at -o * 90
deg). `train_oaa.py` already says so at `--yaw-flip`; the reference checkpoint was trained with the flag
off. Checked on data without any model (`yaw_sign_check.py`, 400 train samples, 2-8 kHz inter-ear level
difference of each slot against a depth-derived left-minus-right nearness): slots 0 and 2, where both signs
agree, r = +0.114 / +0.117; slots 1 and 3, r = +0.114 / +0.117 with the dataset sign and -0.114 / -0.117 with
the model's labels. The correlation is weak but all four slots agree, and it matches the Ambisonic convention
the sibling validated against depth. The measured response is a physical quantity, so F-meas places it at
the physical yaw. Arm F takes the model's labels, so in F the shared ear pattern is turned by 180 deg at
slots 1 and 3 (components with odd m get the wrong sign there). This is a confound of the F-meas vs F pair,
written below, and a point for the sibling's reading of F.

Gates, enforced in code (failure -> `fmeas_T1_INVALID.json`, exit 3): measured left / right ear pattern
points to its own side at 1.5-7.5 kHz; the yaw check above has the stated signs; the frozen wrapper
reproduces the stored reference test mean within 0.001 m; my rescoring of the sibling's stored weights
reproduces the sibling's own test means within 0.001 m (where the sibling's result file exists).

Rule (the sibling's): test split, per-image cos-latitude x mask MAE; a difference counts if > 0.014 m, the
image-bootstrap 95 % CI lower end > 0.010 m, and all three test scenes agree. Readings, fixed now:
- M1, F-meas better than F-brand by the rule -> the measured directional structure adds something a
  random basis of the same size does not, at equal frozen evidence.
- M2, F-meas vs F (learned): "learned better" by the rule -> on frozen tokens the fixed adjoint read is not
  enough and the directivity has to be learned at this level; "fixed measured better" by the rule -> the
  measured response at the physical orientation beats the learned one; neither -> no supported difference,
  i.e. learning the response is not needed in this test. Because of the yaw confound, M2 does not separate
  "fixed vs learned" from "physical vs labelled orientation"; separating them needs one more arm (F learned
  at the physical yaw), which is the sibling's to register and is not run here.
- F-meas vs G is reported with the same rule, description only. Val and per-scene numbers for every pair.

Cost: 25-step timing run on the node A card, no metric computed: 0.745 s/step -> 0.91 GPU-h of training,
about 1.05 GPU-h with scoring (F-meas plus rescoring of three stored arms).

Limits written now: the frozen tokens are deep features after inter-observation fusion, not ear signals,
so a physical response need not apply to them and a negative result says little about using the measured
response at the input; rows above 7.5 kHz (11 of 16) use a fit that explains <= 0.5 of the ear signal on
held-out scenes (<= 0.22 above 8 kHz); the power pattern is mostly non-negative, so this fixed read is close
to a convex mixture, unlike a learned signed read; one seed, one dataset, simulated ears.

## 7. F-meas result (12-14 15:34 KST, Mac date output; VALID, all gates passed; seed 0, node A card, 0.80 GPU-h training + 0.17 GPU-h scoring)

| arm (test / val MAE, m) | test | val | apartment_2 | frl_apartment_5 | office_4 |
|---|---|---|---|---|---|
| G, generic read (sibling) | 0.2437 | 0.2757 | 0.2914 | 0.2463 | 0.1932 |
| F, learned directivity, labelled yaw (sibling) | 0.2833 | 0.3064 | 0.2864 | 0.3669 | 0.1966 |
| **F-meas, measured directivity fixed, physical yaw** | **0.3355** | **0.3490** | 0.3140 | 0.4517 | 0.2408 |
| F-brand, random basis (sibling) | 0.3525 | 0.3695 | 0.3311 | 0.4703 | 0.2562 |

- M1 met, barely: F-meas is better than F-brand by 0.0170 m (CI 0.0147..0.0193; scenes +0.017 / +0.019 /
  +0.015). The measured directional structure carries a little more than a random basis of the same size.
- M2: **learned better**. F beats F-meas by 0.0522 m (CI 0.0491..0.0553; all three scenes, 0.028 / 0.085 /
  0.044). On frozen tokens a fixed back-projection with the measured response is not enough; of F's gain
  over the random basis (0.069 m) the fixed measured response recovers about a quarter. The yaw confound
  works against F here (F has the mislabelled slots), so it does not explain F's lead.
- Description: G beats F-meas by 0.0919 m in all three scenes (and beats F by 0.040 m in the pooled mean,
  the sibling's R1 to judge). Train loss of F-meas at the last epoch 0.0187.
- What it does and does not say: the fixed measured read is not admissible as the read-out on these
  tokens; learning the read is needed at this level. It does not test the measured response at the input
  (the tokens are deep features after fusion), and 11 of 16 rows rest on a weak fit. The sibling pair files
  were not yet in this clone when the scorer ran, so the rescoring gate had nothing to compare in-run; checked
  afterwards against them: my rescoring of the stored F / F-brand / G weights differs from the sibling test
  means by 4e-6 / 8e-6 / 1.3e-5 m (tolerance 0.001 m).
- Limit of this conclusion (added 12-14 18:43 KST by the hear360-b session, review R1218-4): F-meas used the
  same frozen encoder. What is shown is the fixed measured read **on a frozen encoder that was trained
  with wrong heading labels (90 / 270 swapped)**. The case where the encoder too is trained with physical
  headings was not tested, and this must not be cited as a negative result on spherical reads in general.
  Reopening condition: if a reference model with physical heading labels is trained for another reason,
  rerun only the read-out pair on that checkpoint (G vs Fphys, about 2 GPU-h; see
  `experiments/sphfield_20261214/README.md`).
