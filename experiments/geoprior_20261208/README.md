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
