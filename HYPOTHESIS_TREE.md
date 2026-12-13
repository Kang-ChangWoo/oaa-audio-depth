# HYPOTHESIS_TREE — HEAR360 geometry prior (updated 2026-12-08)

Root H: geometry-prior learning (stage 1, no audio) and acoustic->geometry identification
(stage 2) are separable, and separating them improves pair efficiency.

- **L1 decoder weights as the prior** (A1 scratch / A2 frozen / A3 fine-tuned / A4 shuffled) — running
  - L1a plain depth autoencoder — DEAD: latent has as many numbers as the depth map -> identity
    (ae_val 0.049 m). Not a prior.
  - L1b latent masking 0.75 — WEAK: ae_val 0.052 m, still near identity (encoder spreads
    information over latent positions). Used by the running Phase A; its result is read as
    "decoder initialisation", not "geometry prior".
    Interim (epoch 99 of 400, val, not a verdict): A1 0.609, A2 0.401, A3 0.472, A4 0.753 (flat
    since epoch ~50). The initialisation speeds up learning and only with true pairing; A1 is
    falling about twice as fast as A2, so "faster" vs "better" is undecided until the curves flatten.
    Epoch 229 (val): A1 0.352, A2 0.314 (flat), A3 0.336, A4 0.730. Frozen reaches each level in
    58-75% of the scratch epochs; fine-tuned fits train better and validates worse than frozen.
    **Now the main line (discovery-first, 2026-12-08):** split the gain into speed / pair
    efficiency / stability with Phase E (scratch vs frozen at 5% and 1% pairs). See NEXT_TARGET.md.
  - L1c input-patch masking (standard MAE) — implemented, not run; run only if L1b shows a
    decoder effect.
- **L2 range support as the interface (method D V3)** — implemented, not run. [DO NOT CITE until unit correction (2026-12-11): computed by a script that treats the stored cubemap z-depth as range]: every number in L2, L2c and J1 below
  - stage 1: depth-only decoder from direction-wise range histograms under echo-like corruption;
    stage 2: echo -> q with the decoder frozen. Arms d / dshuf / dscr / dft.
  - known risk (physics check): the magnitude input resolves direction at hemisphere scale, so
    per-cell q is mostly prior-filled.
  - **ownership (HQ 2026-12-08):** the acoustic evidence operator echo -> q(d|r) is owned and
    validated on real recordings by the Echo Hearing line. This lineage keeps the PRIOR side:
    the interface definition (`range_support.py`: K 16 delay-uniform bins, 16x32 directions,
    corruption model), the depth-only decoder and its ceiling curve. The learned echo -> q arms
    (`phaseD.sh d/dshuf`) are held as the in-simulation reference for that operator, launched
    only on HQ's call; cheapest experiment now = `stage1_sup.sh` (no audio, one card, ~1 h).
  - **sharpened question (2026-12-08, from `support_baseline.py`):** without a prior, range
    support only reaches the reference model's accuracy class (0.237 m at 100% pairs) if it
    is known at ~11 deg (0.276 m); at the hemisphere scale the physics check found (90 deg)
    it gives 0.900 m, worse than the mean depth map (0.751 m). All four numbers: test split,
    per-image cos-weighted MAE (rewritten 2026-12-08; the first version set a val number beside
    the test reference). So either a geometry prior closes 0.90 -> ~0.24, or the echo carries much finer direction than ILD shows. The stage-1 ceiling
    at 90 deg decides which: ceiling(90 deg) <= ~0.35 m -> "coarse range evidence + prior"
    explains audio depth (the claim); ceiling(90 deg) >= ~0.6 m -> the prior cannot do it and the
    acoustic side must be resolving direction finely (interface too lossy as designed).
  - **counter-evidence to the support definition (2026-12-08, `evidence_profile_check.py`):** the
    energy envelope of a clean simulated echo is further from the depth histogram (W1 0.82 m; origin-corrected 2026-12-08, first version 0.98)
    than the dataset-mean histogram is (0.38 m); the noise floor alone flattens it (mass beyond
    6 m 0.08 -> 0.40). So "q = depth histogram" is not what echo ENERGY delivers; the verified
    acoustic observable is arrival TIME (first-echo onset vs nearest surface, 0.976). The depth
    histogram stays valid only as a target for a learned reader. Cheapest next step on the prior
    side: add a stage-1 variant conditioned on first-arrival range per coarse direction
    (min depth per cell, low-passed) and compare ceilings at equal angular resolution.
  - **L2c A x B joint check (HQ conference 2026-12-08), registered before running:** Developer B's
    label-free per-heading range-energy profile (4 headings x 18 hop bins, no model) placed as
    coarse sector support and scored by this lineage's prior-free scorer
    (`profile_as_support.py`, val, CPU). Reading fixed in advance: (i) informative = MAE clearly
    below the shuffled-clip control; (ii) supports the joint hypothesis = best label-free variant
    within 20% of the GT-histogram oracle at the same layout and below the mean-scalar constant
    (0.846 m); (iii) otherwise the profile needs a learned reader. Variants (energy, r^2-compensated
    energy, onset one-hot) and both layouts are all reported. Expected from the earlier energy
    counter-evidence: raw energy fails (ii).
    **Result (val 1200): reading (iii).** Energy 1.13 m, onset 1.10 m, r^2-compensated 3.29 m (area-preserving rebinning, recomputed) vs
    oracle 0.71-0.73 m and mean scalar 0.846 m; no better than the mean echo profile (1.14 m).
    Kept: the profile is weakly directional (within-clip Spearman 0.16-0.23, energy only) and
    clip-specific (shuffled 1.17 m). Even the oracle only matches the mean map (0.751 m), so a
    model-free reader plus prior-free decoder is closed; the open form is learned reader + prior.
  - fallback L2b if echo -> q fails while the ceiling holds: per-observation range profile +
    first-harmonic direction as the evidence object.
- **Process failures (not hypothesis failures), fixed:** equal epochs at 10% pairs = 10x fewer
  steps (under-trained); nondeterminism 9.26% > 5% bar; 4-scene data copy broke the split.

Separate lineage, not mixed in: CDR (capture-defect randomisation) = robustness contribution.
Closed: AFM / backbone swaps (no further repeats).

## Joint A x B (Research Conference decision, HQ 2026-12-08)
- **J1 label-free acoustic range profiles as A's range support** — registered 2026-12-08; RESULT the same day: val 1.084 m (sector) vs 1.086 (direction-free) vs mean map 0.751 -> no usable range evidence without a prior; the sector assignment adds nothing. Consequence: B's claim, if any, must rest on the cross-heading task T1 (pose-shuffled control decides); A's interface needs a learned acoustic operator, not raw energy profiles.
  B's per-heading 18-bin echo-tail energy profiles (no model, no depth) are mapped onto A's K 16 tof support as 90-degree
  sectors and decoded with A's prior-free expectation decoder (`support_baseline.py`) on the validation split.
  Prediction from A's ceiling table: about 0.9 m (GT support at 90 deg decodes to 0.912 m, the train-mean map is 0.751 m).
  Reading: clearly below 0.751 m -> waveform-derived range evidence is richer than the decoder-free ceiling suggests and
  becomes the shared evidence object; at or above -> the acoustic prior's value must come from finer-than-hemisphere
  direction (B's cross-heading task T1), tested next by the pose-shuffled control. Code: devB branch
  `experiments/devB_acoustic_prior/profile_support_eval.py`; result goes to both VERIFIED_KNOWLEDGE files.
- **J2 B's SSL encoder as the init of A's acoustic operator (arm d)** — adopted by HQ 2026-12-09 (conference round 2), registered here.
  Arms (A's `phaseD.sh` recipe, 10 % pairs, equal steps, deterministic, seed 0, one card each): `d` = range-support
  bottleneck + frozen stage-1 decoder, encoder from scratch; `dssl` = identical but the encoder path (enc / tf_pe / pose_emb /
  intra / inter, 125 tensors) initialised from B's 6-epoch SSL checkpoint `ssl_b1_s0/last.pth` (md5 034dec98…, NFS copy
  `hear360_ckpt/ssl_b1_s0_last.pth`). Verdict = `score_perimage` + `paired_ci` on test (GO >= 5 %, CI > 0) only.
  Prediction: dssl below d -> the acoustic prior carries cross-heading geometry usable by A's interface (combine lineages);
  equal -> redundant with the interface (keep lineages separate). Launch: `hq_launch/j2.sh <gpu> <d|dssl> [seed]` on n11
  HEAR360 cards after locking (HQ runs it).
  **Superseded (HQ 2026-12-09):** replaced by the additivity arm — B's SSL encoder + A's FROZEN depth-pretrained decoder on A's harness (`geoA_a2ssl_p01_det_s0`, `ENC_INIT=... TAG=ssl phaseA.sh <card> a2 0`, running on n1 GPU7 since 2026-12-08 21:44 UTC). Read against A's a2 (0.3024) and a1 (0.3149) per-image test with paired CI; additive ≈ 7–8 % over a1, redundant ≈ 4 %. Scratch reference = A's harness value; B's own scratch (0.3599) differs by recipe (warm-up 80 vs 40 ep, harness defaults).


## After the direction reset (2026-12-09): full-pair main setting, target = placement of ranges at 11-90 degrees

Candidates from the Atlas note (HQ reference, hypotheses not directives). Prior work looked up first
(one web search round, not exhaustive; own reading, to be re-checked before any claim):
microphone-position embeddings exist in array-agnostic speech/spatial-audio models, absolute or relative
to the array centre (PhaseCoder arXiv 2601.21124; GI-DOAEnet microphone positional encoding, reused in
arXiv 2611.00894; Geo-DConv arXiv 2607.18658, relative coordinates through Fourier features). Not found:
attention whose score depends only on the relative pose of two channel tokens, or on the pose of an
output ray relative to a channel, for echo-to-depth. Echo-depth work found (Beyond Image to Depth,
Zhu et al. 2023, ultrasonic-echo depth) uses no pose encoding. The reference model of this repo already
has ray queries, a per-observation pose embedding and a ray-to-observation geometric attention bias.

- **H-a relative-pose attention between channel tokens and output-ray tokens (RICE-like)** - registered, not run.
  Cheapest check, done with existing ablation checkpoints (val, `err_scale_decomp.py`, eval only):
  MAE / part of the error at 11-45 deg / 45-90 deg / 90 deg-image / range content:
  reference 0.270 / 0.042 / 0.059 / 0.048 / 0.111; no geometric bias 0.280 / 0.043 / 0.067 / 0.050 / 0.110;
  no ray embedding 0.276 / 0.043 / 0.062 / 0.050 / 0.110; no pose embedding 0.313 / 0.044 / 0.072 / 0.056 / 0.130;
  no TF positional code 0.267 / 0.041 / 0.058 / 0.048 / 0.108.
  Reading: the relative-geometry terms the model already has move the 11-90 deg placement error by at
  most 0.01 m (single checkpoints; smaller than the seed spread), and the 11-45 deg part does not move
  at all (0.041-0.044 in every variant). So a better ENCODING of pose is unlikely to be the lever by
  itself; what is missing is a CUE for direction below 45 degrees in the input (magnitude spectra only).
  Order therefore: Phase F first (does inter-channel phase supply the cue?). H-a is run only if Phase F
  shows the cue is there, and then as relative-pose attention over time-difference features.
- **H-b nearest-surface distance from the first echo as a scale-anchor token** - registered, answered by
  an existing diagnostic, not run. On the reference model (val) the exact per-image scale makes the
  error worse (0.2773 vs 0.2698) and the exact range distribution of the whole image, a far stronger
  anchor than one distance, changes it by -0.8% (0.2677); even the exact distribution per 90-degree
  sector gives only -10%. Scale is not what the full-pair model lacks. Would be reopened only for a
  setting where scale is the failure (new rooms far outside the training range).
- **H-c placement as discrete assignment of first-order reflections to planes (echo labelling / image
  source; HQ classic scout C3, optional)** - registered 2026-12-09, bound computed, no training run.
  Cheapest check (`plane_oracle.py`, CPU, GT depth only, 60 val images, 64x128 grid, 5 cm inliers):
  K planes fitted by sequential RANSAC, every pixel assigned to its best plane by oracle. MAE (m) for
  K = 3 / 6 / 10 / 20 / 40: 1.65 / 0.46 / 0.23 / 0.10 / 0.06 with the stored depth read as cubemap
  z-depth (the reading in which walls are planar; as range along the ray 2.31 / 0.76 / 0.41 / 0.18 / 0.07).
  Reading: a room-shell decoder (6 planes: walls, floor, ceiling) cannot beat the full-pair reference
  (0.27 m val) even with perfect assignment; it needs >= 10 correctly placed planes to match it and
  ~20 to halve it. Replica rooms are cluttered, and first-order echoes of furniture-sized planes are the
  hard part. So planes alone are not the decoder; at most a coarse scaffold with a learned residual.
  Limits: greedy RANSAC is not the optimal K-plane fit; rays that hit no fitted plane count up to 20 m,
  which inflates small K; the unit is range along the ray, not the stored depth of the table metric.
  Decision deferred to the Phase F read, as HQ asked: if no input cue (phase, short window) moves the
  11-90 degree part, an assignment decoder has nothing to assign from either (the scout's own echo-sar
  test found rank correlation 0.20 for direction in a single observation).
- **H-a result (2026-12-10):** `geoF_relpose_det_s0` test 0.2465 vs ctrl 0.2504 (+0.0039 m, below the
  0.010 m noise floor). **Not measurable on this rig; needs continuous pose data.** With four yaws
  {0, 90, 180, 270} harmonic 4 equals harmonic 0 and the relative score takes only 8 pose values, so the
  rig cannot exercise a relative-pose encoding. Not retried. Reopen only with a dataset of continuous
  or irregular headings.
- **H-d magnitude/coherence-weighted inter-channel phase (registered 2026-12-10, not run).** The raw phase
  planes hurt (-18%) but carry no weighting: silent bins enter at full variance and frames are replicated
  in time. Variant: phase weighted by |X_L||X_R| (or inter-channel coherence over a short window), time
  resampled by averaging instead of replication. Cheapest check first, CPU: per bin, how well does
  weighted vs raw phase predict the direction of the nearest surface on train clips. Run only if that check
  shows weighted phase carries direction information the raw planes bury.
- **Readout check before H-c (2026-12-11, eval only, `readout_check.py` by Codex Sol, reviewed; `results/readout_check_val.json`):**
  on the same 1000 val pairs as the phase probe, the asymmetry computed from the ctrlw4 model's PREDICTED map
  matches the GT asymmetry with R^2 0.962 (left-right and front-back; Spearman 0.98), and the 8 x 45-degree
  sector profile with R^2 0.910 - above the single-pair audio probe (0.831 / 0.632 / 0.556). Caveat: the model
  sees all four headings, the probe one pair, so this is not a like-for-like contest of cues. Reading: the
  model already places ranges correctly at hemisphere and 45-degree-sector scale; the 11-90 degree error is
  not a failure to read direction evidence at that scale. H-c (learned assignment of reflections to planes)
  aimed at coarse placement therefore has little headroom; not registered as a run. The remaining error is
  structure inside sectors (which surface, at which elevation / sub-sector position), which the input cues
  tried so far do not carry.
- **Depth-only layout prior (2026-12-12, CPU).** Piecewise-constant 0.623716 m, PCA ridge 0.333663 m,
  unaligned kNN-8 0.283157 m, and 0.265060 m when yaw-aligning the original eight neighbours. Treat this
  as an oracle diagnostic. The rounded agreement with audio MAE came from different scoring grids and
  different inputs. [Archived result](experiments/geoprior_20261208/results/layout_prior_check_val.json#L23-L30)

### 2026-12-13 CPU audit of the layout-prior comparison

- **Split and source.** Both scores target Replica `data_0422/off3` validation, 1,200 images in
  `apartment_1`, `frl_apartment_4`, and `office_3`. The prior retrieves from 4,800 training maps.
  Both paths use the same scene/front index. CPU re-aggregation gives **0.2651947285 m** for the full-pair
  scratch checkpoint. The separate test score is 0.2377394986 m on three other scenes. [Validation scores](experiments/geoprior_20261208/results/geoF_ctrlw4_det_s0__perimage_val_best.json#L1) · [Test scores](experiments/geoprior_20261208/results/geoF_ctrlw4_det_s0__perimage_test_best.json#L1) · [Scene and sample index](data_0422.py#L73-L102) · [Data loader](data_0422.py#L294-L315) · [Prior split check](experiments/geoprior_20261208/layout_prior_check.py#L158-L170)
- **Units and clamp.** Both targets are Replica cubemap z-depth in metres. The loader takes finite positive
  pixels, clamps the normalized target to `[0, 1]`, and both evaluators restore the 10 m scale.
  The audio output uses a sigmoid. The aligned kNN prediction stays in range through weighted averaging
  of clamped training depths and a bounded train template. The prior scorer applies no prediction clamp,
  so this bound does not extend to PCA ridge or the offset template. [Target preparation](data_0422.py#L285-L305) · [Depth units](VERIFIED_KNOWLEDGE.md#L40) · [Audio head](model/oaa.py#L1404-L1407) · [Prior averaging](experiments/geoprior_20261208/layout_prior_check.py#L76-L82) · [Neighbour maps](experiments/geoprior_20261208/layout_prior_check.py#L113-L128)
- **Weighting and aggregation.** Both report cosine-of-latitude-weighted MAE per image, then average images
  equally. The prior mask-averages each 4×4 target block before taking absolute error and weights
  `64×128` cells by valid-pixel fraction times the coarse row-centre cosine. Audio scores individual
  `256×512` pixels with a binary mask and fine row-centre cosine. The trainer's pooled `val_mae_m` serves
  checkpoint selection. [Prior pooling](experiments/geoprior_20261208/layout_prior_check.py#L28-L43) · [Prior MAE](experiments/geoprior_20261208/layout_prior_check.py#L172-L188) · [Audio MAE](experiments/geoprior_20261208/score_perimage.py#L34-L50) · [Trainer scalar](experiments/geoprior_20261208/train_geo.py#L54-L72)
- **CPU re-score on the archived float16 off3 cache.** Checked all 4,800 train and 1,200 val scene and pose
  keys. The winning kNN variant gives **0.264527 m** at `64×128` (0.000533 m below the archived prior).
  Repeating each prediction cell over its 4×4 block and using the audio scorer's `256×512` weighting and
  aggregation gives **0.274896 m**. This is 0.010369 m above its own coarse-grid score and about 0.0097 m
  above the archived audio score. The float16 cache supports an approximate cross-run comparison.
  [CPU re-score code](experiments/geoprior_20261208/layout_prior_grid_check.py) · [CPU result](experiments/geoprior_20261208/results/layout_prior_grid_check_val.json)
- **Information at inference.** The prior gets 24 absolute means from each held-out validation image's
  own GT depths and valid mask (eight 45° sectors, each with whole, upper, and lower means). Retrieval
  and yaw alignment use these descriptors, with candidate maps from train. Audio inference receives
  four binaural magnitude-STFT pairs and rig poses. GT depth and mask enter its scorer after prediction.
  The reported R² of 0.910 uses the GT mask to measure image-centred whole-sector offsets and covers a different target
  from the prior's 24 inputs. [GT descriptors](experiments/geoprior_20261208/layout_prior_check.py#L55-L73) · [Yaw search](experiments/geoprior_20261208/layout_prior_check.py#L132-L155) · [Audio inputs](experiments/geoprior_20261208/_inp.py#L7-L11) · [Sector readout](experiments/geoprior_20261208/readout_check.py#L67-L84)
- **Exact file parity and audio-conditioned kNN are not verified.** The original full-precision Replica
  off3 renders and matching audio predictions or checkpoint were unavailable in the permitted local paths.
