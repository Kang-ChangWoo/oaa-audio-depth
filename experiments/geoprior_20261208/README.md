# geoprior_20261208 — Vision/Geometry Prior feasibility (HQ directive 2026-12-08 §3)

**Hypothesis (one):** learning spatial geometry structure and identifying that structure from
acoustic observations are separable; a separately-learned geometry prior (decoder) improves the
efficiency and generalisation of acoustic-to-depth learning. **No RGB or depth input at inference.**

Session: n1-hera2 (HEAR360 Vision/Geometry Prior). Separate from the CDR line.

## Design

- **Stage 1** (`stage1_depth_ae.py`): depth autoencoder on the data_0422 **train-split depth maps
  only** (scene-disjoint off3; no extra data). The decoder is byte-compatible with OAAv2Depth's
  `up_stages`+`head` (built from the reference model). Writes `geo_dec.pth`.
- **Stage 2** (`train_geo.py` = `train_oaa.py` + `train_geo.diff`): the reference r8 recipe with
  - `--geo-dec-init <geo_dec.pth>`: decoder initialised from stage 1 (the acoustic fine-skip path
    stays scratch in every arm — it is encoder-side),
  - `--geo-dec-freeze`: arm 2,
  - `--shuffled-echo`: per-batch `roll(1)` of the spec tensor (breaks echo↔depth pairing, keeps
    marginal audio statistics),
  - `--pair-frac F`: fixed train subset (permutation seed 12345, **shared by every arm and seed**).
- Eval: unchanged `eval.py` (architecture and checkpoint contract untouched), Replica off3 test.

## Arms (identical acoustic input recipe, scene-disjoint eval)

| arm | decoder | pairing |
|---|---|---|
| A1 | scratch (reference) | true |
| A2 | stage-1 init, frozen | true |
| A3 | stage-1 init, fine-tuned | true |
| A4 | stage-1 init, fine-tuned | **shuffled** (control) |

A4 carries the same decoder treatment as A3, so A3−A4 isolates the acoustic-specific part of any
gain; "average geometry generation" shows up in A4 too. A secondary free diagnostic: zero-spec
inference of the trained A2/A3 checkpoints (audio-free floor), scored by a standalone script,
not by retraining.

## Pre-registration (2026-12-08; revised same day to 창우's HQ_QUEUE criteria BEFORE any run)

Arm mapping to the HQ_QUEUE comparison: A1 = "A 기존", A3 = "B decoder pretraining + full FT",
A2 = "C frozen decoder", A4 = control. "D Ours" (Acoustic Evidence-Guided Geometry Prior,
q(d|r,e,p) + constrained reconstruction) is designed after Phase A establishes the B/C reference.

**Phase A (decisive experiment 1, low-pair): `--pair-frac 0.1` (480 pairs), seed 0 first
(2 seeds max), 40 ep, Replica off3 (unseen scenes by construction).**
Selection on val only; test touched once for the final table. Criteria (창우 2026-12-08):

- **GO**: best prior arm (A2 or A3) beats the strongest baseline (A1) by ≥ 5% relative MAE at the
  10% budget with the paired per-image CI lower bound > 0, **and** A4 (shuffled echo) does not
  retain that accuracy (echo-swap sensitivity).
- **KILL**: no difference vs plain decoder pretraining at this scale is NOT itself a kill of the
  research question — it kills the "B/C suffice" shortcut; the D method is still built if evidence
  supports acoustic identification. The hypothesis-level KILL: accuracy retained under shuffled
  echo / audio-free (the model never reads the acoustics).
- Decisive experiment 2 (after Phase A, on the best checkpoint): correct echo / other echo from
  the same room / silence / perturbed mic pose; improvement vs channel count 2/4/8.

Seeds ≤ 2 throughout (directive). Stage-1 compute logged separately as the prior's cost.

## Closest prior (to verify before any claim)

**V2E-CCL (CVPR 2026 Findings)** — RGB/material teacher distillation + cross-modal
contrastive, echo-only inference: makes "visual knowledge, echo inference" non-novel; our prior
must come from UNPAIRED geometry data alone. Beyond Image-to-Depth (already a baseline in `comparison/beyond_*`: transfers VISION-trained
knowledge into audio depth — closest work; our prior uses no RGB, only depth statistics),
cross-modal distillation, latent-space alignment, BatVision, EchoDiffusion. If Beyond-I2D's
mechanism subsumes "depth-only prior", the contribution must be the separation analysis +
low-pair efficiency, not the idea of a prior per se.

## Status

- 2026-12-08: package written (stage1, train_geo + diff, this prereg). **No GPU free on n4**
  (cards 0–3 reassigned by 창우; 4·5 finish mgrep m18_s1/m20_s2 in ~1–2 days) — Phase A queued
  to start on the first freed card: stage-1 AE (~1–2 h), then A1..A4 at pair-frac 0.1
  (~2–3 h each, ~12–14 GPU-h total incl. stage 1).

## D method design (V2, written 2026-12-08 before Phase A results)

**Bottleneck = physically interpretable range support.** The acoustic side outputs, per coarse ray
direction r (16×32 grid), a distribution over K log-spaced range bins: q_θ(d | r, e, p).
Implementation reuses existing machinery, no large new network:

- Evidence extraction: ViewEncoder + InterMicAttn unchanged; RayMicAttn's per-ray readout gets a
  K-way linear head (the `range_bins` path of OAAv2Depth already defines log-spaced centers and
  expectation decoding) → q as (B, K, 16, 32).
- Geometry-constrained inference: a small evidence-to-latent conv maps q → (B, 256, 16, 32),
  decoded by the **frozen stage-1 geometry decoder**. D differs from C exactly in the bottleneck:
  C maps an unconstrained 256-dim latent, D forces all acoustic information through the
  K-bin range support per direction (interpretable, low-dim).
- Supervision: end-to-end depth loss only (reflection path length ≠ surface depth, so q is NOT
  supervised with GT depth bins; it stays an uncertain observation). Diagnostics, not losses:
  entropy of q vs per-ray error, and decisive-experiment-2 swaps.
- Justification bar (prereg): D is only claimed if it (i) matches or beats B/C on the main
  comparison AND (ii) passes the echo-swap/silence sensitivity tests AND (iii) q's uncertainty
  correlates with error (otherwise the interpretable bottleneck bought nothing and D is reported
  as a negative design result).

**Prereg amendment (2026-12-08, before any arm finished):** pair-frac 0.1 runs use
`--epochs 400 --warmup-ep 40` (equal OPTIMIZER-STEP budget to the full-data 40-ep recipe,
~5.8k steps, same schedule shape). Equal-epoch at 0.1 pairs was a design error: 580 total steps
leaves every arm near initialisation (a1 on n12 showed exactly the sigmoid-init signature,
val 1.65 m / AbsRel 1.9 at nominal ep15 = 225 steps). Selection stays val-based (best.pth).

**Prereg amendment 2 (2026-12-08, before any arm finished):** `--warmup-ep 80` (= 10× the
reference oaa_r8_fin warmup 8; the first launch used 4×10 by mistake) and `--val-every 10`
(40 val checks per run = the reference's 40; at pair-frac 0.1 the 1200-sample val pass costs more
than the 480-sample train pass). Total optimizer steps and selection rule unchanged.

**Prereg amendment 3 (창우 2026-12-08, before any arm finished):**
- Stage 1 latent masking `--mask-frac 0.75` (run `geo_ae_m75_s0`; val is scored under the same
  fixed-seed mask). Plain AE latent 256×16×32 = depth map size (ratio 1.0) → identity map
  (ae_val 0.039/0.049 m), not a prior. Phase A loads `geo_ae_m75_s0/geo_dec.pth`.
- Phase A runs `--deterministic --seed-python-rng` (run names `geoA_<arm>_p01_det_s<seed>`):
  measured run-to-run spread 9.26% (detcheck 2026-10-18) > the 5% GO bar.
- GO test: `score_perimage.py` (per-image test MAE json, best.pth) → `paired_ci.py A1 vs best of
  A2/A3` (paired bootstrap 10k, GO = rel ≥ 5% and CI lower > 0); same script for A3 vs A4.

## D method V3 (2026-12-08, written before any Phase A arm finished and before any D run)

**Change from V2.** V2 let the acoustic side emit q and trained an evidence-to-latent conv on the
paired data. V3 fixes the MEANING of q before any audio is seen: stage 1 (`stage1_support_dec.py`)
trains `ev_to_lat + up_stages + head` on depth maps only to decode depth from the direction-wise
range support `q* = depth_to_support(depth)` (`range_support.py`: per 16x32 direction cell, the
histogram of depths over K range bins), corrupted the way an echo would deliver it (range blur,
angular blur up to 90 deg, leak of the direction-averaged range profile, missing directions).
Stage 2 (`train_geo.py --range-evidence K --geo-dec-init ... --geo-dec-freeze`) learns only
echo -> q; the fine skip is removed, so q is the whole acoustic->geometry interface. q is still
not supervised with depth bins: the frozen decoder defines what a q means.

Why this is the hypothesis in its sharpest form: the prior (range support -> scene geometry) is
learned without a single audio sample and with a physically defined input, so it can be trained
on any depth collection; the paired data only has to teach the low-dimensional map echo -> q.
It also removes the identity-autoencoder problem by construction (K*512 numbers vs 131k pixels,
within-cell arrangement discarded) instead of by masking.

**Physics check (CPU, 320 train-scene samples, `physcheck_onset_ild.py`).** Clip 2799 samples at
48 kHz = 58.3 ms = 10.0 m round trip; STFT hop 160 = 0.57 m, 18 real frames -> K = 16 bins
uniform in range (0.64 m, `--spacing tof`) is what the input resolves. First-echo onset range vs
2nd-percentile depth: Spearman 0.976 (within scene 0.86-0.99). Early-echo ILD vs hemisphere
depth asymmetry: peak |rho| 0.95 (shuffled null 95th pct 0.139), cosine-shaped over azimuth ->
the magnitude input identifies direction at about HEMISPHERE scale, not at 11.25 deg cells.
Consequence, stated up front: a per-cell q is mostly prior-filled; the corruption model
(angular blur + leak) is there for that reason, and `d_diag.py` measures the effective angular
resolution of the learned q rather than assuming it.

**Runs (seed 0 first; second seed only for arms inside the decision).**
`hq_launch/stage1_sup.sh` (K 16 tof; ceiling curve = val MAE of the decoder from exact support
and from support low-passed to 11/22/45/90 deg/direction-free), then `hq_launch/phaseD.sh`:

| arm | bottleneck | stage-1 weights | pairing | answers |
|---|---|---|---|---|
| d | q, K=16 | ev_to_lat+decoder frozen | true | the method |
| dshuf | q | frozen | shuffled | what the prior alone gives |
| dscr | q | none | true | bottleneck without prior |
| dft | q | init, fine-tuned | true | is freezing needed |

**Pre-registered reading (same recipe, 10% pairs, val-selected best.pth, test once):**
- D adopted only if `paired_ci.py` d vs best(A2,A3): CI lower > 0 AND d vs dshuf: rel >= 5%,
  CI lower > 0 AND decisive-2 (`decisive2_probe.py`): samescene and silence both worse than
  correct with CI lower > 0.
- d ~ dscr -> the gain is the low-dimensional bottleneck, not the geometry prior (report so).
- d worse than A2/A3 but ceiling(90 deg) far below A-arms -> interface is right, echo -> q is
  the failure: next lineage = per-observation range profile + first-harmonic direction (the
  physically identifiable object) instead of per-ray q.
- ceiling(direction-free) ~ ceiling(exact) -> depth on this dataset is explained by the range
  profile alone; no claim about direction-wise evidence.
- `d_diag.py`: Spearman(entropy of q, cell error) <= 0 -> "uncertain observation" wording dropped.

**Closest prior, verified by reading (2026-12-08).** V2E-CCL (Ismail, Malik, Ong, CVPR 2026
Findings): frozen RGB depth teacher distilled into an echo student, echo-only inference,
forward-facing 128x128; the prior needs RGB paired with echo; no low-pair regime, no
shuffled/silence control. Yun et al. ICCV 2023 (arXiv 2309.11081): vision-to-audio distillation,
omnidirectional depth from binaural audio -> we do not claim first 360 audio-only depth.
Beyond Image to Depth (arXiv 2103.08468): RGB+echo at inference. BatVision (arXiv 1912.07011):
audio-only GAN decoder, no prior. GRADE (arXiv 2609.10756, radar): reports a diffusion depth
prior "does not improve the radar estimate by itself" -> the objection our dshuf/dscr arms answer.
EchoDiffusion (AAAI 2025): abstract only read; body unverified. Not found in ~12 searches (absence,
not proof): echo/audio depth with a depth-only-pretrained decoder or a per-ray range distribution.
Needed wording: "prior learned without any audio-paired data; no RGB at any stage".
