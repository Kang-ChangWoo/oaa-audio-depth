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
| independent signal dimensions in the 8 channels | **about 4**: eigenvalues 1, 0.35-0.79, 0.35-0.77, 0.17-0.48, then <= 0.04, <= 0.03, ~0, ~0 |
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
