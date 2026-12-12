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
leaves every arm near initialisation (the first a1 launch showed exactly the sigmoid-init signature,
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

## Budget justification and prereg amendment 4 (2026-12-08, all arms at epoch ~89 of 400)

**Why 400 epochs at 10% pairs, and how strong that reason is.** Three constants of the recipe
count OPTIMIZER STEPS, not epochs: the cosine horizon, the warmup, and the weight EMA
(decay 0.999 per step, time constant 1000 steps) whose weights are the ones validated and saved.
At 10% pairs an epoch is 15 steps instead of 145, so 1000 steps is 67 epochs: any budget much
below ~3 EMA time constants after warmup scores a model that is still partly its initialisation
(the first launch, 40 epochs = 580 steps, gave val 1.65 m for exactly this reason). Equal steps
(~5.8k) keeps all three constants at the reference's proportions. This shows a SHORT budget is
invalid; it does not show that the full 400 epochs are needed.
**Measured so far (val, EMA weights; warmup ended at epoch 80):** A1 1.76 -> 0.80 m, A2 0.79 ->
0.45 m, A3 0.79 -> 0.60 m, each still falling 0.05-0.09 m per 10 epochs at the last check, so
none of the true-pair arms is near convergence at 22% of the budget. A4 (shuffled) has been flat
at 0.745-0.747 m for five checks with a flat train loss (0.051): it converged by epoch ~50.
**Practice elsewhere (from memory, papers not re-read this cycle, so not a verified source):**
limited-data training usually fixes the number of updates rather than epochs (StyleGAN2-ADA and
DiffAugment fix images shown; few-sample BERT fine-tuning studies of Mosbach et al. 2021 and
Zhang et al. 2021 report that more iterations, not fewer, are needed), with selection on
validation. Equal-epoch comparison is the convention that under-trains the small-data arm.
**Over-fitting.** 480 pairs are seen 400 times. Selection is the best validation check
(`best.pth`, every 10 epochs), so over-fitting after the best check costs GPU time, not validity.
No arm's val has risen yet; the train/val gap (A2 train L1 ~0.21 m vs val 0.45 m) is watched.
**Cheaper alternatives considered.** Equal epochs: invalid (above). Shorter cosine horizon: would
change the recipe mid-comparison and needs all arms rerun. Early stopping on val: valid, adopted
below. Val every 10 epochs: already in (amendment 2).

**Amendment 4 (early stop, same rule for every arm, written at epoch ~89 before any arm met it):**
a run may be stopped when epoch >= 130 (warmup + 50) and its best val MAE has improved by < 1%
relative over the last 5 validation checks. The reported checkpoint is `best.pth` as before;
the stop epoch is reported with the result. `hq_launch/earlystop_check.sh` only reports
eligibility; stopping is HQ's action. Expected: A4 eligible at epoch 130 (saves ~5 GPU-h);
the true-pair arms are not expected to be eligible before ~epoch 250.
**Phase D budget:** same recipe and the same rule (the D-vs-A paired test needs an identical
schedule). Launch `d` and `dshuf` first (<= 15 GPU-h, `dshuf` likely stops by epoch ~130);
`dscr`/`dft` only if `d` passes its first reading. Full-budget cost for reference: 7.5 GPU-h/arm.

**Amendment 5 (2026-12-08, before any D or stage-1-support run; from RELATED_WORK.md).**
Corruption model gains a solid-angle-weighted leak, per-bin gain and a spurious longer-range
mode. The stage-1 ceiling at "direction-free" support is read as the global-histogram + prior
baseline (Nishimura et al. 2020): if it matches the ceiling at 90 deg, direction-wise q adds
nothing over a global range profile and D is reported as such. Wording limits adopted from
RELATED_WORK.md "Claims we must not make" (no "first histogram-to-depth with a prior", no
"posterior/uncertainty" language for a deterministic decoder, no identifiability claim).

## Phase E: pair-budget sweep of the frozen-decoder finding (prereg 2026-12-08, before any Phase E run and before any Phase A arm finished)

**Question.** Phase A (10% pairs) shows the frozen pretrained decoder learning faster than the
scratch decoder, with the gap closing as scratch catches up (34% at epoch 99, 11% at epoch 229).
Which of three things does the pretrained decoder actually improve: convergence speed, pair
efficiency, or training stability?

**Runs.** `hq_launch/phaseE.sh <card> <a1|a2> <1|5> 0`: scratch (a1) and frozen (a2) at 5% (240
pairs) and 1% (48 pairs), seed 0, four runs. Pairs are nested prefixes of the Phase A permutation
(1% in 5% in 10%). The fine-tuned arm is not repeated (it trails frozen at 10%). Stage-1 weights
are the Phase A ones (trained on depth maps of all 4800 train images, no audio): the premise is
that depth without paired echo is the cheap resource.

**Measured quantities (all three reported whatever the outcome).**
1. Speed: first validation check at which val MAE falls below fixed levels, per arm and budget.
2. Pair efficiency: test MAE of `best.pth` (validation-selected), scratch vs frozen, with the
   paired per-image bootstrap CI (`score_perimage.py`, `paired_ci.py`), at 1 / 5 / 10%.
3. Stability: number and size of validation increases, and train loss vs val MAE at the end.

**Reading (fixed now).** Relative gap (scratch - frozen) / scratch on test after the full budget:
grows as pairs shrink (1% > 5% > 10%) and CI lower bound > 0 at 1% and 5% -> pair-efficiency gain.
Near zero at all budgets while the speed ratio holds -> speed-only gain, reported as
steps-to-accuracy and not as an accuracy claim. Frozen worse than scratch at some budget -> the
budget where the prior stops helping is reported, not dropped.

**Budget (HQ_ORG_V8 section 10 a).** Each run sees 192,000 training samples (= 40 full-data
epochs), like every Phase A arm: 5% = 800 epochs (6400 optimizer steps), 1% = 4000 epochs (8000
steps, because 16 micro-batches per epoch round up to 2 steps, the second from 5 micro-batches;
same for both arms). Expected ~7.5 GPU-h per run, 30 GPU-h total, four cards in parallel.
Why not shorter: at 10% the scratch arm was still improving 1.5% per 10 epochs at 57% of the
budget, so halving the budget would measure speed only and hand the frozen arm an accuracy win
it may not have; the question here is the converged gap. Cheaper alternatives considered:
(i) read the answer from Phase A alone: gives one budget, cannot show a trend in pairs;
(ii) half budget for both arms: rejected for the reason above; (iii) 5% only: two budgets give
a line with no check, so 1% is kept. Early stop: amendment 4 applies unchanged (report-only
checker; stopping goes through HQ). A second seed is run only for a budget whose CI straddles 0.

**Phase A control a5 (prereg 2026-12-08, Phase A at epoch ~260, before a5 exists).** Why does
the frozen decoder help? Two readings: (P) the stage-1 weights carry usable depth structure;
(R) not training the decoder is itself a regulariser at 480 pairs (fine-tuned a3 fits train
better, validates worse, and its decoder ends 0.27 relative L2 from the stage-1 weights, nearly
as far as the scratch decoder's 0.30). a5 = decoder frozen at its random init
(`hq_launch/phaseA.sh <card> a5 0`, `--geo-dec-freeze-random`), same recipe and budget as a2
(400 epochs, ~7.5 GPU-h, one seed; the budget cannot be cut because a5 is compared with the
converged a2). Reading fixed now: a5 within 5% of a2 on val best -> (R), the "pretrained"
part is not what helps and the claim becomes "freeze the decoder at low pair budgets";
a5 clearly worse than a1 -> (P); in between -> both contribute, reported as such.

**Phase A arm a2in75 (prereg 2026-12-09, before the run and before any test score).** Dose test
of the prior's quality, the complement of a5. Stage 1 V2 (`hq_launch/stage1_v2.sh`, input-patch
masking 0.75, standard MAE: the encoder never sees 75% of the depth map, so the decoder must
complete geometry; ~1 GPU-h) then
`GEO_RUN=geo_ae_in75_s0 TAG=in75 bash hq_launch/phaseA.sh <card> a2 0` (frozen, same recipe,
400 epochs, ~7.5 GPU-h, one seed; same budget because it is compared with the converged a2).
Reading fixed now, on per-image val of best.pth and the unselected last epoch: a2in75 better
than a2 by >= 3% -> the content of the stage-1 weights matters and a stronger prior is the way
to enlarge the gain (method V2); within 3% -> prior quality is not the lever at this pair
budget; worse -> completion-trained decoders transfer worse than reconstruction-trained ones,
reported as such. Read together with a5 (random frozen decoder): a5 ~ a2 ~ a2in75 means the
gain is regularisation only.

**Seed 1 of scratch and frozen (prereg 2026-12-09, after the seed-0 test verdict, before the runs).**
Seed 0 on test: scratch 0.3149, frozen 0.3024, +0.0125 m, CI [0.0082, 0.0169], 4.0% (bar not
passed). `hq_launch/phaseA.sh <card> a1 1` and `... a2 1`: same recipe, same 480 pairs, model and
sampler seed 1 (the second and last seed, per the two-seed rule; 400 epochs each, ~7.5 GPU-h,
budget as justified for Phase A). Reading fixed now: the 4% gain is kept as a finding only if
seed 1 also gives frozen < scratch on test with paired CI lower bound > 0; both seeds are reported
side by side, no averaging into a single favourable number. If seed 1 does not reproduce, the
decoder-initialisation effect is recorded as not separable from seed noise at 10% pairs.

**Amendment 7 (futility stop for a5, written 2026-12-09 at a5 epoch 35, val 1.80 m at epoch 29
vs scratch 1.25 m and frozen-pretrained 0.75 m at the same epoch).** If at the epoch-129
validation check a5's val MAE is above 0.93 m (twice the scratch arm's 0.4657 m at that epoch),
a5 is stopped there and recorded as "stopped, futility": a decoder frozen at random init is then
clearly worse than scratch, which is the reading (P) fixed in the a5 prereg (the pretrained content,
not the act of freezing, carries the effect). Otherwise it runs to 400 epochs. The freed card goes
to the seed-1 frozen run. Applied automatically by a watcher; `last.pth` and the log are kept.

## Control: is the gain geometric, or generic decoder pretraining? (prereg 2026-12-09, before any of these runs)

Objection (external review via HQ): a 4% gain cannot be told apart from "any pretrained decoder".
It is a fair one: the Phase A stage 1 is a latent-masked depth autoencoder whose validation error
(0.052 m) is close to the unmasked identity autoencoder (0.049 m, see `hq_launch/stage1_v2.sh`), so
its decoder was never forced to complete geometry. The frozen arm so far is therefore *generic
depth-decoder pretraining*; nothing measured yet shows a geometric constraint at work.

Three frozen decoders, same depth maps (train split only), same stage-1 budget, same stage 2
(`phaseA.sh a2`, seed 0, 10% pairs), differing only in what stage 1 had to learn:

| stage 1 | what the decoder must know | stage-2 run |
|---|---|---|
| `geo_ae_scr16_s0` (16x16 tiles permuted) | depth values and local surface, **no layout** | `geoA_a2scr_p01_det_s0` |
| `geo_ae_m75_s0` (Phase A) | reconstruct a depth map from a full latent (generic) | `geoA_a2_p01_det_s0` (done, 0.3024) |
| `geo_ae_in75_s0` (75% of input tiles hidden) | **complete** unseen layout | `geoA_a2in75_p01_det_s0` |

Readings, fixed now (per-image test MAE, paired differences; a difference counts only if the
image-level CI excludes 0 and all three test scenes agree in sign):
- scr no better than scratch (0.3149) and worse than Phase A frozen: the gain needs scene layout in
  the decoder, i.e. it is geometric content, not decoder pretraining as such.
- scr equal to Phase A frozen: the gain is generic; the claim shrinks to "a depth-pretrained decoder
  converges faster" and the geometry-prior wording is dropped.
- in75 better than Phase A frozen: a completion prior adds something a generic decoder lacks; this
  is the arm a geometry-prior claim would rest on. in75 equal or worse: no evidence for it.
Known weakness of scr: tile borders are discontinuous, which also changes local statistics at the
borders; a failure of scr is therefore weaker evidence than a success of in75.
Budget: 2 stage-1 runs (~1 GPU-h each) + 2 stage-2 runs (~8.5 GPU-h each), one seed each.

**Amendment 8 (2026-12-09, CI).** Paired CIs are also reported with whole scenes resampled
(`paired_ci.py --cluster scene`). off3 has 3 test scenes, so that interval has only 27 possible
resamples and its ends are the extreme scenes; the per-scene differences are printed and are the
honest reading: a gain is called consistent only if every test scene has the same sign.
Phase A seed 0 re-read this way: frozen vs scratch +4.9% / +3.6% / +3.4% (all three scenes);
fine-tuned vs scratch +3.5% / +8.2% / -4.4% (one scene worse) -> only the frozen arm is consistent.

**Queue order changed (HQ 2026-12-09):** Phase E 1% pair first, then scratch seed 1, the scr control,
Phase E 5%, in75.

## Phase F: does inter-channel phase reduce the placement error at full pairs? (prereg 2026-12-09, before either run)

Setting: the main one (all 4800 pairs, reference recipe of `oaa_r8_fin`). Why: on the reference model
only 0.011 m of 0.270 m (val) is arrangement inside 11-degree cells, and the exact range distribution
of the image does not help (0.268); the error is the placement of ranges at 11-90 degrees. The input is
magnitude only, so the time/phase difference between channels, the physical cue for direction, is
discarded before the model. This pair asks whether giving it back moves that part of the error.
It is a diagnostic for the design of a placement module, not the method itself (phase input is known).

Runs: `geoF_ctrl_det_s0` and `geoF_ipd_det_s0` (`hq_launch/phaseF.sh <card> <ctrl|ipd> 0`), same seed,
deterministic, ~8 GPU-h each, one seed. A single run against the published checkpoint is not readable:
non-selected seeds of this family spread by several cm on val.

Reading, fixed now (per-image test, paired; "better" = image-level CI excludes 0 and all three test
scenes agree in sign), plus `err_scale_decomp.py` on val for both:
- ipd better AND its placement part (w1 at 16 px minus w1 of the whole image) smaller than ctrl's:
  phase carries placement information the magnitude model lacks -> build the placement module on
  explicit inter-channel time/phase interaction; that module is then the method to develop.
- ipd equal or worse: phase in this form does not help here; the placement module must come from
  another cue; not repeated with other seeds.
- ipd better but the placement part unchanged: the gain is elsewhere; report where the decomposition puts it.

**Phase F amendment 1 (2026-12-09, Changwoo's review; both runs at epoch ~8 of 40, no test number exists).**
(1) *Bar above the seed term.* The original rule ("image-level CI excludes 0") would pass a pure seed
difference: two frozen-decoder runs differing only in seed gave 0.0082 m, CI [0.0047, 0.0119] (RUNS.md),
and Developer B's two matched full-pair scratch seeds differ by 0.0101 m on test. New rule: ipd counts
as better than ctrl only if the LOWER end of the image-level paired CI on test is above **0.010 m**
(the larger of the two measured seed differences) and all three test scenes agree in sign. A positive
difference whose CI lower end is at or below 0.010 m is "undecided (inside the seed term)", not a gain.
For the decomposition, the 11-90 degree part must shrink by more than 0.010 m (near-identical
checkpoints of this model vary by 0.011 m in that part: 0.099-0.110). Chosen over a second ctrl seed
because it costs nothing; if the result lands in the undecided band, the second ctrl seed is the next step.
(2) *Heading-label control.* Phase planes could help as a label of which heading / ear a channel is,
not as a direction cue of the sample (the same concern `core/pairfeat.py` records for the level
difference). Added arm `geoF_ipdmean_det_s0` (`hq_launch/phaseF.sh <card> ipdmean 0`, ~8 GPU-h, same
seed): identical input layout, but every sample receives the same phase planes, the train-set mean
per channel (`ipd_mean.py`), in training and evaluation. Reading: the cue claim needs ipd better
than ipdmean by the same rule as (1). If ipdmean matches ipd, any gain over ctrl is a channel label
or extra capacity, and phase as a direction cue is not supported.
(3) Evaluation scripts now build the input from the run's own args (`_inp.py`); before this they fed
magnitude planes only and could not score a phase-input run.
Measured before launch (`ipd_mean.py`, train 4800): the mean phase planes are **identical for all four
headings** (max abs difference 0.0 between slots; the sin plane only flips sign between the two ears;
rms cos 0.371, sin 0.069), because every position appears with all four fronts and the slots are cyclic.
So the mean planes hold no heading label, only the ear sign; the ipdmean arm therefore controls for
"two more input planes + ear sign + capacity", and the heading of each channel is already given to
every arm by the pose embedding. Not covered by this control: phase planes taken from a different
sample (distribution-matched but unpaired); added only if ipd beats ipdmean and the claim is pursued.

**Phase F amendment 2 (2026-12-09, HQ: independent decisive experiments run in parallel; ctrl and ipd at
epoch ~16 of 40, no test number exists).** Two more arms against the same `geoF_ctrl_det_s0`, same
seed and recipe, ~8 GPU-h each, one seed. They do not depend on the ipd result: each tests a different
way of reducing the 11-90 degree placement error.
- `geoF_relpose_det_s0` (`phaseF.sh <card> relpose 0`): hypothesis H-a. The inter-observation attention
  is replaced by one whose score depends only on the relative pose of the two observations (query and
  key rotated by harmonics of the observation's yaw, ear as a half-turn; `relpose.py`, same parameter
  count, 527,104 per round). Checked on CPU before launch: output unchanged by a common yaw offset
  (5e-7) and by relabelling both ears, changed when relative yaws change, masked observations have no
  influence, full model forward/backward runs. Scope: only the channel-to-channel half of the RICE idea;
  the ray-to-channel half already exists in the reference as an additive geometric bias.
- `geoF_dual_det_s0` (`phaseF.sh <card> dual 0`): a second magnitude STFT with a short window
  (64-sample window, 16 hop; existing `--pair-feat dualres`) next to the reference one. Reason: placing
  a range in a direction needs the arrival time of each echo per channel; the reference STFT hop is
  0.57 m of path. Tests time resolution without phase.
Reading for both: same rule as amendment 1 (CI lower end above 0.010 m on test, three scenes agree),
plus the decomposition row. A gain below the bar is "undecided". If both this and ipd pass, the next
arm is their combination; if none passes, the placement error is not reachable by input cue or pose
encoding at this capacity and the line needs a different idea, to be said plainly.

**Phase F result, ctrl vs ipd (2026-12-10; per-image test, n 1200, validation-selected best.pth).**
ctrl 0.2504 m, ipd 0.2960 m: -0.0455 m, CI [-0.0498, -0.0412], -18.2%, 26% of images better; scenes
-2.1% / -47.8% / -6.5% (apartment_2 / frl_apartment_5 / office_4). Val 0.2862 vs 0.3326. Decomposition
(val): 11-90 deg part 0.106 vs 0.123, range content 0.120 vs 0.135. Registered reading: "ipd equal or
worse: phase in this form does not help here; not repeated with other seeds". That stands.
What the result does NOT show: that phase carries no placement cue. The ipd run fits the TRAINING data
worse (final train loss 0.0153 vs 0.0087) and was still improving at epoch 39 (val 0.3157, ctrl flat
at 0.28 since epoch 33), and the constant-plane control `geoF_ipdmean_det_s0` reproduces ipd's first two
epochs almost exactly (loss 0.2411 / 0.0515 vs 0.2398 / 0.0517; ctrl 0.0956 / 0.0503). So the two extra
input planes themselves slow the optimisation, whatever they contain.

**Phase F amendment 3 (2026-12-10, written with ipdmean at epoch 2 and relpose at epoch 1; before any
zero-init run).** The control decides between two readings when it finishes:
- ipdmean ends near ipd (test within 0.010 m of ipd, far from ctrl): the loss comes from how extra
  planes enter the stem, not from phase. Then the cue is untested, and the fix is arm `geoF_ipdz_det_s0`
  (`phaseF.sh <card> ipdz 0`): same phase planes, but their stem weights start at zero and the magnitude
  plane keeps its in_ch = 1 initial scale (`--extra-plane-zero-init`), so the model starts as ctrl and
  can only add the cue. The short-window arm is then run as `geoF_dualz_det_s0` (same fix) instead of
  `dual`, since plain `dual` would carry the same confound.
- ipdmean ends near ctrl: the sample's own phase planes are what hurts; ipd is dropped, `dual` runs as
  registered, no ipdz.
Bar for ipdz / dualz vs ctrl: amendment 1 (CI lower end above 0.010 m, three scenes agree).

**Phase F results, control and relative-pose arm (2026-12-10; per-image test n 1200, same ctrl 0.2504).**
| arm | test | vs ctrl (m) | image CI | rel | scenes (apartment_2 / frl_apartment_5 / office_4) | val | 11-90 deg part (val) |
|---|---|---|---|---|---|---|---|
| ctrl | 0.2504 | - | - | - | - | 0.2862 | 0.106 |
| ipd (phase planes) | 0.2960 | -0.0455 | [-0.0498, -0.0412] | -18.2% | -2.1 / -47.8 / -6.5% | 0.3326 | 0.123 |
| ipdmean (constant planes) | 0.2415 | +0.0089 | [0.0069, 0.0110] | +3.6% | +5.4 / -1.1 / +6.4% | 0.2766 | 0.104 |
| relpose (relative-pose inter attention) | 0.2465 | +0.0039 | [0.0020, 0.0058] | +1.6% | +2.9 / +1.9 / -0.9% | 0.2790 | 0.105 |
Readings by the registered rules:
- Amendment 3 branch: the control is 0.0545 m from ipd and 0.0089 m from ctrl -> the sample's own phase
  planes are what hurts, not the extra-plane layout. ipd dropped; `dual` runs as registered (started on
  the freed card); ipdz / dualz not run. My mid-run guess (layout) was wrong.
- relpose: CI lower end 0.0020 m, below the 0.010 m bar, one scene negative, placement part unchanged
  (0.105 vs 0.106) -> **undecided (inside the seed term)**, i.e. no supported gain. H-a in this form
  (channel-to-channel half only, pose embedding kept) does not move the placement error. The combined
  arm with Developer B's encoder is therefore not launched (HQ condition).
- A calibration that comes for free: a control with no information about the sample "gains" 0.0089 m
  with an image-level CI that excludes 0 ([0.0069, 0.0110]). So in this harness an image-level CI above
  zero means nothing by itself; differences up to ~0.01 m between two deterministic runs are
  run-to-run variation (here triggered by two constant input planes). The 0.010 m bar of amendment 1 is
  confirmed as the minimum, and relpose's +0.0039 is smaller than the null control's +0.0089.

**Phase F amendment 4 (2026-12-10, Changwoo's review; registered before launch).** The ctrl of this
harness (0.2504, warmup 8) is 5% weaker than Developer B's deterministic scratch on B's own trainer
(0.2376, warmup 4, seed 0), and that gap is the size of the 0.010 m bar. Two differences: warmup and the
trainer fork (`train_geo.py` here, B's `train_oaa.py`). Run `geoF_ctrlw4_det_s0` (`phaseF.sh <card>
ctrlw4 0`): ctrl with warmup 4, same seed, deterministic, ~8 GPU-h. Reading: ctrlw4 near 0.2376 (within
0.010 m) -> the gap is warmup and the forks agree; ctrlw4 near 0.2504 -> the gap comes from the fork and
is found by diffing the two trainers before any further arm. **Until it reads, every Phase F arm that
beats ctrl (including dual, ipdz, dualz) is "reading on hold": a gain could be warmup recovery, not a cue.**
If warmup 4 is the better recipe, every later arm uses it and is compared with ctrlw4.

**Scope of the phase-input negative result.** The phase planes (`data_0422.py`, IPD branch) carry no
magnitude or coherence weighting (one global constant 0.6476), so phase in silent / noise-only bins enters
with the same variance as the magnitude plane, and nearest time resampling replicates frames many times.
The -18% therefore belongs to that form (unweighted per-bin phase, replicated in time). Not tested:
magnitude- or coherence-weighted phase with matched resampling; recorded as a hypothesis, not run.

**Relative-pose attention, scope (review item 3).** The rig has four yaws {0, 90, 180, 270}: harmonic 4
of the yaw is identical to harmonic 0 (a dead dimension) and the relative score can take only 8 distinct
pose values (4 yaw differences x same/other ear). The undecided result is a limit of this rig, not a
test of H-a: "not measurable on this rig; needs continuous pose data". Not retried here.

**Phase F amendment 5 (2026-12-10, registered before launch): weighted phase arm `geoF_ipdw_det_s0`**
(`phaseF.sh <card> ipdw 0`, ~8 GPU-h, seed 0, warmup 8 so that it pairs with the existing ctrl).
Fix of the two defects named in review item 2: `IPD_MODE=wcoh` in `data_0422.py` (env-gated, default
unchanged) replaces the raw planes by the complex coherence of a 3x3-smoothed cross-spectrum times an
energy gate e/(e+median e), resampled bilinearly instead of nearest replication; scale 1.6837 matches the
magnitude plane's std (`ipd_wcoh_scale.py`, 200 train clips). CPU check before launch: the weighted
planes have mean magnitude 0.070 in the quietest 25% of magnitude bins vs 0.562 in the loudest 25%; raw
planes are 0.648 in every bin. Reading: bar of amendment 1 against ctrl; reading on hold until
`geoF_ctrlw4_det_s0` reads (amendment 4). If ipdw is no worse than ctrl, the raw-phase -18% was the
weighting defect; if it passes the bar, phase carries a cue in this form.

**Phase F amendment 6 (2026-12-10, Changwoo's review of amendment 5).** Two corrections.
(a) *The H-d gate was loosened.* Amendment 5 checked only that the weighting suppresses quiet bins, which
shows the weighting works mechanically, not that weighted phase carries direction information; the arm
was launched on that. The registered gate has now been run (`phase_probe.py`, CPU, after the launch, so
it cannot have shaped it): per binaural pair, features pooled to 16 frequency x 8 time bands, ridge probe
fit on 2000 train pairs, tested on 1000 scene-disjoint val pairs; targets = depth asymmetry about the
pair's heading (left-right, front-back). Val R^2 (lr / fb):
raw phase 0.803 / 0.387; weighted phase (nearest) 0.809 / 0.593; weighted (bilinear) 0.815 / 0.591;
magnitude L,R 0.662 / 0.366; magnitude + weighted phase 0.831 / 0.632; shuffled-target controls -0.10 to
-0.01 for every feature set. Reading: weighted phase carries direction information beyond magnitude
(+0.17 lr, +0.27 fb in R^2) and beyond raw phase in front-back (+0.21); raw phase already carries the
left-right information, so the -18% of the raw-phase run is a failure of how the planes enter the model,
not an absence of cue. Gate passed (clip-level decodability; it says nothing yet about pixel placement).
(b) *Resize confound.* `wcoh` resamples time bilinearly, the raw planes use nearest, so `geoF_ipdw_det_s0`
changes weighting and resize together: it is marked **confounded (weighting + resize)** and kept, not
deleted. Added mode `wcohn` (same weighting, nearest resize) and arm `geoF_ipdwn_det_s0`
(`phaseF.sh <card> ipdwn 0`, ~8 GPU-h, seed 0, warmup 8): ipdwn vs ipd isolates the weighting; ipdw vs
ipdwn isolates the resize. Started on the first of this session's cards to free. Reading on hold until
`geoF_ctrlw4_det_s0` reads (amendment 4).

**Phase F amendment 7 (2026-12-10, HQ 18h; before `geoF_ctrlw4_det_s0` has read).** (i) Bar raised to the
deterministic seed term measured at full pairs, **0.014 m** (Developer B): a gain counts only if the
image-level CI lower end is above 0.014 m and all three test scenes agree. (ii) Branch on ctrlw4, fixed now:
ctrlw4 within 0.010 m of 0.2504 -> dual stays read against ctrl (its CI lower end 0.0107 is below 0.014,
so it is "undecided" under (i) regardless); ctrlw4 within 0.010 m of 0.2376, or below 0.2404 -> one run
`geoF_dualw4_det_s0` (`phaseF.sh <card> dualw4 0`: dual at warmup 4, seed 0, ~8 GPU-h) read against
ctrlw4. Between the two bands: report the number, run dualw4 as well (warmup 4 is then the better
recipe). Started automatically on the first freed card by the rule above.

**Phase F: warmup-4 control read and amendment 8 (2026-12-10).** `geoF_ctrlw4_det_s0` test **0.2377**
(val 0.2652): vs the warmup-8 ctrl +0.0127 m [0.0104, 0.0151], +5.1%, scenes +7.3 / -0.4 / +8.3%. It
matches Developer B's deterministic warmup-4 scratch on B's trainer (0.2376) -> the 5% gap between the
two harnesses was warmup, not the trainer fork; warmup 4 is the better recipe and the baseline from now
on (published 0.2368 reproduced in this harness too). Branch of amendment 7: ctrlw4 is 0.0127 from
0.2504 -> `geoF_dualw4_det_s0` runs. The warmup-8 dual (0.2373) vs ctrlw4: +0.0005 m [-0.0012, 0.0022]
-> **its +5.3% over the warmup-8 ctrl was warmup-level recovery; no evidence for the short-window cue yet.**
Amendment 8 (before launch): per amendment 4, the weighting-only phase arm runs at warmup 4 as
`geoF_ipdwnw4_det_s0` (`phaseF.sh <card> ipdwnw4 0`) and is read against ctrlw4; the warmup-8 `ipdwn`
is not run. Its comparison with raw phase (warmup 8) is lost; the question it answers is the one that
matters for the method: does weighted phase add to the best scratch. Bar 0.014 m (amendment 7).

**Phase F amendment 9 (2026-12-11, Changwoo's review b; registered before launch).** dualw4 is the only arm
that put real information on the time axis (hop 16: ~176 real frames instead of ~18 replicated 28x) and
the only one to move (+0.0073 m vs ctrlw4, seed 0). One more deterministic seed pair in the same harness:
`geoF_ctrlw4_det_s1` and `geoF_dualw4_det_s1` (`phaseF.sh <card> ctrlw4 1`, `... dualw4 1`), ~8 GPU-h each,
node C cards 4 and 5. Reading, fixed now: the effect is called real if the seed-1 pair is also positive
with its image-level CI above 0 AND the two seed-pair differences agree within their own spread (mean of the
two > half their absolute difference); then it is reported as "+x m on two seed pairs", with the seed
spread of each arm (ctrlw4 s0 vs s1, dualw4 s0 vs s1) printed next to it. If seed 1 is <= 0 or its CI spans
0, the seed-0 result was a draw. Phase F is not declared closed until this reads.

**Phase F result, seed-1 pair (2026-12-11; per-image test n 1200, deterministic, warmup 4).**
ctrlw4 s1 0.2560, dualw4 s1 0.2600: -0.0039 m [-0.0069, -0.0010] (val +0.0066). Seed 0 was +0.0073.
The sign flips -> by amendment 9 **the seed-0 gain of the short window was a draw; no effect.**
Seed spread of each arm on test: ctrlw4 s0 vs s1 0.0183 m (7.7%, all scenes), dualw4 0.0295 m (12.8%).
So the deterministic seed spread at full pairs in this harness is 0.018-0.030 m, larger than the 0.014 m
used as the bar, and the warmup-4 scratch that matched the published 0.2368 is the better of two seeds.
**Phase F closed:** raw phase, constant planes, weighted phase, short-window STFT and relative-pose
attention give no effect beyond seed spread at full pairs; none moves the 11-90 deg placement part.

## Phase G: conditional choice of the second heading (prereg 2026-12-12, HQ direction 1ce479c section 5; before any run)

Question: with two observed headings instead of four, does choosing the SECOND heading from what the first
heading's echo says reduce depth error over a fixed choice? Placement error falls from 0.220 to 0.159 m when
observations go 2 -> 8, so the choice of which directions to listen to may matter.
Model: the full-pair deterministic warmup-4 scratch, both seeds (`geoF_ctrlw4_det_s0`, `_s1`), no retraining.
Two-heading input = the other two headings' channels set to zero, the same mechanism as its training-time
subset augmentation (up to 4 of 8 channels zeroed), so this input is inside the training distribution.
For every start heading h0 (each of the 4) and every val / test image, score the three candidates h0 + h
(h != h0), per-image MAE (table metric). Policies, all keeping h0:
random (mean of the three), farthest (h0 + 180 deg), best fixed relative offset (+90 / +180 / +270, chosen on
VAL, applied on TEST), oracle per image (the best candidate on that image, an upper bound, uses the answer).
Reading, fixed now: headroom = best-fixed minus oracle on test, paired per image, per seed and per start
heading. If headroom is small (oracle within 0.01 m of best fixed on both seeds), conditional selection is
closed. Only if headroom is clear on both seeds is a small selector built (input: the first heading's echo
only; backbone frozen; unseen audio not allowed) and it must beat best-fixed on test (unseen rooms) with a
paired difference whose sign agrees on both seeds. Budget: eval only, <= 2 GPU-h, node C card 5.
Prior work to cite and separate from: AIR, FewShotRIR + Active (HQ note); this test is echo-only, fixed
position, yaw choice at equal acquisition cost.

**Phase G result (2026-12-12; eval only, 0.415 GPU-h, `heading_select.py` by Codex Sol, CIs re-computed by it from the raw
per-image matrices; `results/heading_select_*`).** Test, 1200 images, pooled over the four start headings (MAE, m):
| seed | four headings | random 2nd | farthest (180) | best fixed (val) | oracle | best fixed - oracle [CI] | random - best fixed [CI] | oracle != best fixed |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.2377 | 0.2720 | 0.3183 | 0.2491 | 0.2379 | 0.0112 [0.0104, 0.0120] | 0.0229 [0.0217, 0.0242] | 54% |
| 1 | 0.2560 | 0.2944 | 0.3432 | 0.2695 | 0.2547 | 0.0148 [0.0139, 0.0159] | 0.0249 [0.0236, 0.0261] | 53% |
Reading by the rule: headroom above 0.010 m on both seeds -> **a selector is warranted** (not yet a result:
the oracle uses the answer). Notable: with the per-image best second heading, two headings match four
(0.2379 vs 0.2377; 0.2547 vs 0.2560). Choosing the farthest heading is the worst policy.

**Phase G selector (prereg 2026-12-12, before fitting).** Input: the start heading's own echo only (its two
magnitude channels pooled to 64 frequency x 8 time bands, plus weighted phase as in `phase_probe.py`) and the
start slot; never audio from unheard headings. Output: one of the three relative offsets (multinomial logistic
regression on standardised features, L2 chosen by 5-fold CV inside the fitting set). Labels: the best offset
per image from seed 0's VAL matrix (1200 images x 4 starts); the backbone is untouched. Fit on VAL only,
evaluate on TEST (unseen rooms) for both seeds (seed 1 labels never used). Pass: selector MAE below best-fixed
on test with a paired per-image CI above 0 on BOTH seeds and all three test scenes agreeing in sign; report
selector minus oracle as the remaining gap. CPU only. If it fails, conditional selection from one echo is
closed (no RL, no larger model in this budget).
Raw per-image matrices (npz, git-ignored, kept in the run tree): 46e1bdca54098ac7c8ba791b918ce6be heading_select_geoF_ctrlw4_det_s0_test.npz;40f6e1b422401e5344271c7c498bb939 heading_select_geoF_ctrlw4_det_s0_val.npz;75c2a42857c0e3c3fb9a424552936e49 heading_select_geoF_ctrlw4_det_s1_test.npz;dd4575ca8d74a23168729e6c543021db heading_select_geoF_ctrlw4_det_s1_val.npz;

**Phase G selector result (2026-12-12; CPU; `heading_selector.py` by Codex Sol, reviewed; `results/heading_selector_test.json`).**
Test, best fixed minus selector: seed 0 +0.0010 m [0.0003, 0.0018], seed 1 +0.0001 [-0.0007, 0.0010]; frl_apartment_5
worse with the selector on both seeds; selector minus oracle 0.0101 / 0.0147 m (it closes ~10% / ~1% of the headroom);
oracle-label accuracy 48% / 46% (chance 33%); label-shuffled control 0.2501 / 0.2706 (worse than best fixed).
CV chose a very strong L2 (C = 1e-5), i.e. a selector close to the best fixed choice. **FAIL by the registered rule
(seed 1 CI spans 0, one scene negative): conditional choice of the second heading from the first heading's echo is
closed in this budget** (no RL, no larger selector). The headroom itself (0.011-0.015 m, two oracle-chosen headings =
four) stays on record as a measured upper bound; the first echo does not carry what is needed to pick the second.
