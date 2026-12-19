# ambi_20261213 — does a single higher-order Ambisonic echo place ranges better than four binaural rotations?

Registered 2026-12-13, before any result exists. Line: HEAR360 B (new-contribution search).

## Why this, and what is already closed

The full-pair model's error is mostly angular placement at the 11-90 degree scale (VERIFIED_KNOWLEDGE,
angular-scale decomposition). The four-yaw binaural rig samples only first-order circular harmonics plus
the second-order cosine; the vertical component is unsampled (docs/HEAR360_DIAGNOSTIC_DRAFT.md). Every
attempt to get more placement out of the SAME measurement is closed in FAILED_DIRECTIONS.md: phase / ILD /
IPD / ITD inputs, short-window STFT, relative-pose attention, second-heading selection, SSL encoder init,
decoder pretraining and range-profile priors, cyclic averaging, GCC-PHAT, backbone swaps, pose-corrected
averaging over neighbouring positions. None of these is repeated here.

What is new is the measurement. The April Replica capture already holds Ambisonic impulse responses of
order 1, 3 and 5 (4 / 16 / 36 channels) at exactly the poses of the binaural set (same 18 scenes, 400
steps each, same renderer settings: 48 kHz, 20,000 indirect rays, materials off, source and receiver at
the same point). They were never used for depth. No rendering is needed.

Rig facts used in the design: source, receiver and depth camera coincide, so a first-order return at
delay t from direction d is a surface point at range c t / 2 along d; the order-N receiver resolves
direction at roughly 180/N degrees. The Ambisonic direct arrival is at sample 0 and only in channel 0
(binaural: sample ~49, HRTF delay). Two renders of the same position differ by ray-tracing noise
(omni-channel correlation ~0.8 between yaw steps), so arms that should differ only in order are cut from
ONE order-5 render by truncation, not taken from the separately rendered order-1 / order-3 files.

## Common definitions

- Data: Replica off3 split (train 12 scenes 4,800 / val 1,200 / test 1,200), targets and metric unchanged
  (stored z-depth, 256x512, per-image cos-latitude x mask weighted MAE, mean over images).
- Ambisonic input: unnormalised order-5 response of the FRONT step only (one capture), first 2,799
  samples (58.3 ms), truncated to order N = first (N+1)^2 channels.
- Beams: (N+1)^2 fixed directions (Fibonacci sphere, in the front step's ERP frame), beam signal =
  sum_nm Y_nm(direction) a_nm(t). Real signals, then the reference magnitude STFT (512 / 400 / 160),
  one plane per beam. Magnitude of raw SH channels would lose the sign that carries direction; beams
  keep direction in magnitude, as the binaural ears do.
- Convention (channel order, normalisation, axes, whether the stored frame turns with the agent) is not
  documented for these files. It is fixed by X1 on TRAIN scenes only and then frozen.
- Noise floor for trained arms: 0.014 m (deterministic seed term at full pairs). A difference counts only
  if it exceeds 0.014 m, the image-level CI lower end is above 0.010 m, and all three test scenes agree.
- Seeds: seed 0 first. Seed 1 only for the pair named in each experiment, never more than two.

## X1 — model-free acoustic image (CPU)

Question: is range-by-direction information physically present in one order-N echo, before any learning?

Method: plane-wave beams on a 16x32 ERP grid; per direction, envelope of the beam signal; range estimate
= c t / 2 at (a) first arrival above a threshold relative to the beam's peak, (b) energy centroid.
Threshold and estimator are chosen on train scenes. z-depth targets are converted to range with
range = z / max|ray component| for the comparison and the estimate is converted back for the table
metric. Convention search on 4 train scenes (80 steps each): ACN order, {N3D, SN3D}, 48 signed axis
permutations, {frame fixed in the world, frame turning with the agent}; score = mean per-image Spearman
correlation between estimated and true range over directions.

Readings, fixed now:
- Convention found: the best convention beats every convention outside its symmetry class by a clear
  margin AND a wrong-yaw control (beams rotated by 90 / 180 / 270 degrees) falls to the level of the
  others. If not found, X2 and X3 do not start and this is reported.
- Information present: val per-image MAE of the order-5 image below the train-mean depth map (0.751 m),
  and not increasing as the order drops 5 -> 3 -> 1 would contradict the premise. Reported for orders
  1..5 with the per-image direction correlation.
- No pass bar on absolute accuracy: earlier model-free binaural readers sat at 1.10 m; the image is a
  diagnostic and a figure, not a method.

## X2 — order ladder with a learned reader (GPU, <= 3 GPU-h per arm, seed 0)

Question: with the same network and recipe, does accuracy improve with Ambisonic order, and does one
order-5 capture beat four binaural rotations?

Harness: `train_oaa.py`, single observation with all planes stacked in the stem (the existing stackall
path), deterministic, 40 epochs, warmup 4, lr 5e-4, batch 3 x accum 11, no observation dropout (one
observation). Validation-selected `best.pth`, scored per image on test and val.

| arm | input | planes |
|---|---|---|
| sbin8 | binaural, 4 yaws x 2 ears (reference input, stacked) | 8 |
| amb1 | order-1 beams | 4 |
| amb3 | order-3 beams | 16 |
| amb5 | order-5 beams | 36 |
| amb0 (second wave) | omni channel only | 1 |

Readings, fixed now (rule = the noise-floor rule above):
- R1 order: amb5 better than amb1 by the rule. Ladder reported as is; a non-monotone step inside
  0.014 m is not read.
- R2 one capture vs four rotations: amb5 better than sbin8 by the rule.
- R3 mechanism: the 11-90 degree placement part of the val error (`err_scale_decomp.py`) is at least
  0.010 m lower for amb5 than for sbin8.
- R4 against the channel-wise reference (ctrlw4, test 0.2377 / 0.2560 on two seeds): reported, not a
  pass bar; the stacked reader is weaker than the channel-wise one by construction.
- If R2 passes: seed 1 for sbin8 and amb5 (one more pair), then the channel-wise / pose-aware reader for
  beams is the next design step. If R2 fails: recorded as "no supported gain from order-5 beams with a
  stacked reader"; no further arms without a new reason.
- Caveats written now: single dataset, simulated ideal SH receiver (no array aliasing, no sensor noise),
  36 planes vs 8 is more input, and sbin8 uses four emissions where amb5 uses one.

## X3 — does the vertical part matter? (GPU, one arm, <= 3 GPU-h, seed 0)

amb5h: only the sectoral components (|m| = n, 11 channels) of the same order-5 render, 11 beams on the
horizon ring. Reading: amb5 better than amb5h by the rule -> the elevation components carry depth
information the yaw-only rig cannot sample; error also reported in three elevation bands
(|lat| < 30, 30-60, > 60 degrees). Otherwise: no supported effect of the vertical part.

## Budget

X1 CPU only. X2 first wave 4 arms (~2 GPU-h each, measured 168 s/epoch for stackall earlier), second
wave amb0. X3 one arm. Total planned <= 14 GPU-h; no arm above 3 GPU-h.

## Related work checked before registration (2026-12-13; [abstract only] unless marked)

- Yun, Na, Kim, "Dense 2D-3D Indoor Prediction with Sound via Aligned Cross-Modal Distillation", ICCV 2023
  [body read]: audio-only ERP depth with a co-located sweep, binaural input only. Closest task.
- Zhu, Rahtu, Zhao, "Beyond Visual Field of View", arXiv 2207.01136 [body read]: binaural echoes at four
  headings rendered from Ambisonic responses, plus RGB; Ambisonics is never the network input.
- Yeon et al., "EchoScan", TASLP 2024 [body read]: six-microphone ring -> floorplan and height map; no
  array-resolution ablation.
- Poschadel et al., "Room Geometry Estimation from Higher-Order Ambisonics Signals using CRNNs", AES 150,
  2021: each added order (up to 4) improves three shoebox dimensions from passive recordings. Closest
  "order ladder"; the output is three numbers, not a depth map.
- Same group, "DOA Estimation of Noisy Speech using CRNNs with HOA Signals", EUSIPCO 2021: order gains
  hold in simulation but stop beyond order 2 on measured responses. This is the objection a
  simulation-only ladder must expect; it is why the caveat "ideal SH receiver" is written above.
- Classical range-by-direction imaging of spatial impulse responses: Tervo et al., Spatial Decomposition
  Method, JAES 2013; Park and Rafaely, plane-wave decomposition, JASA 2005; Lovedee-Turner and Murphy,
  3D reflector localisation with a spherical array, JASA 2019. X1 is this family applied to a monostatic
  echo; it is a baseline, not a claim.
- Not found: dense panoramic depth from Ambisonic or spherical-array echoes, or a study isolating the
  vertical components for dense geometry. "Not found" is the result of one search, not a novelty claim.

## X1 result (2026-12-13, CPU; `results/x1_convention_search.json`, `results/x1_val.json`)

- Convention found (registered reading met): ACN, SN3D, frame fixed in the world, axes diag(1, -1, -1)
  to the zero-yaw ERP frame. Train (320 images) direction Spearman 0.870, margin to the next symmetry
  class +0.083 (paired 95% CI +0.075 to +0.093); wrong-yaw controls 0.280 / 0.028 / 0.282. Frozen in
  `convention.json`. Range estimator chosen on train: energy centroid.
- Information-present reading NOT met as registered: val (1,200) table-metric MAE for orders 1..5 =
  0.762 / 0.772 / 0.846 / 0.926 / 0.988 m against the train-mean depth map 0.751 m. The order-5 image is
  0.237 m worse than the mean map, and MAE gets worse as the order rises.
- What is present: the ordering of ranges over directions. Per-image direction Spearman for orders 1..5 =
  0.782 / 0.892 / 0.905 / 0.893 / 0.884, mean map 0.437. So the untrained image ranks near and far
  directions well but its metres are wrong (the energy centroid is not a calibrated range). This is the
  same pattern as the earlier binaural model-free readers (needs a learned reader); it is not evidence
  for or against X2. No calibration is fitted after the fact.
- X2 / X3 start condition (convention found) is met.

## Amendment 1 (2026-12-13, before any X2 / X3 number exists): definition of amb5h

X1 shows the stored polar axis lies along the ERP forward axis, not the vertical, so the registered
"sectoral components" are not a horizontal subset (the 11 planes would have rank 6). amb5h is redefined
as 11 beams equally spaced on the horizon ring, formed with the full order-5 weights. Each such beam is
symmetric about the horizontal plane, so the arm keeps order-5 azimuth resolution and cannot tell up
from down. The reading is unchanged. Arms sbin8 and amb0 were already training when this was written;
neither depends on it.

## Amendment 2 (2026-12-13): cards

All arms run on two cards of one node, two at a time: sbin8 and amb0 first (independent of the
convention), then amb5 and amb3, then amb1 and amb5h. Approved budget for X2 + X3: 14 GPU-h.

## Amendment 3 (2026-12-13 22:34 KST by commit time, review item: input amplitude; written BEFORE the measurement)

The binaural arm reads peak-limited wav files; the Ambisonic arms read the renderer's unnormalised
response (`data_ambi.py`, `__getitem__`). No input normalisation is on in the launcher, and the encoder
stem is conv (with bias) -> GELU -> conv with no normalisation before it (`model/oaa.py`, ViewEncoder).
Check: mean, std and per-plane mean of the model input (magnitude STFT planes) over the same 64 evenly
spaced train samples for every arm. "Large" is fixed now: the ratio of the overall mean between sbin8
and any Ambisonic arm is 3x or more in either direction. If large: the runs started so far are marked
INVALID (input scale mismatch) and kept, and all arms restart with the same `--inst-norm`. If not: the
numbers are recorded and the runs continue.

### Amendment 3 result (2026-12-13; `results/input_amplitude_check.json`)

| arm | planes | mean | std | max | per-plane mean (min - max) | mean / sbin8 |
|---|---|---|---|---|---|---|
| sbin8 | 8 | 0.2047 | 0.4426 | 17.79 | 0.193 - 0.219 | 1.00 |
| amb0 | 1 | 0.1594 | 0.2206 | 2.48 | 0.159 - 0.159 | 0.78 |
| amb1 | 4 | 0.1945 | 0.2407 | 5.40 | 0.194 - 0.196 | 0.95 |
| amb3 | 16 | 0.2338 | 0.2859 | 11.67 | 0.212 - 0.271 | 1.14 |
| amb5 | 36 | 0.2609 | 0.2977 | 12.88 | 0.235 - 0.313 | 1.27 |
| amb5h | 11 | 0.2507 | 0.2973 | 13.28 | 0.236 - 0.263 | 1.22 |

Every ratio is inside 0.78 - 1.27, far from the 3x threshold: the unnormalised Ambisonic response is on
the same scale as the wav input (the stored responses are not an order of magnitude smaller). By the
rule written above the runs continue and no `--inst-norm` restart is made. Left as a caveat: sbin8 has a
heavier upper tail (std 0.44 and max 17.8 against 0.22 - 0.30 and 2.5 - 12.9).
For the record, `--inst-norm` (`model/oaa.py`, OAA.forward) standardises log1p(magnitude) over the time
axis separately for every plane and every frequency row. It would therefore remove the level difference
between planes (between ears, between beams) at each frequency, which is the direction cue in magnitude,
and keep only each plane's own time pattern. If normalisation is ever needed here, one common scale per
sample (or per arm) keeps the between-plane ratios; it is a one-line change and costs a rerun of the arms.

## Review note on X1 (2026-12-13; `x1_bias.py`, `results/x1_bias_val.json`, CPU, 750 val images)

The X1 metre reading stays recorded as not met, but it is NOT used as evidence about whether range
information is present: estimator and threshold were chosen by rank correlation on train scenes and the
reading was in metres, and the chosen estimator (energy centroid over the whole 58 ms window) is late by
construction.

Measured (range in metres over the 16x32 directions; truth mean 2.10, median 1.75, std 1.36; window
centre 5.00 m):

| order | predicted mean | median | std | bias (pred - truth) | bias, near half | bias, far half | slope on truth |
|---|---|---|---|---|---|---|---|
| 1 | 2.43 | 2.45 | 0.64 | +0.33 | +0.89 | -0.02 | 0.27 |
| 2 | 2.67 | 2.61 | 0.82 | +0.56 | +0.92 | +0.34 | 0.42 |
| 3 | 2.84 | 2.78 | 0.92 | +0.74 | +1.02 | +0.57 | 0.47 |
| 4 | 2.98 | 2.94 | 0.95 | +0.88 | +1.13 | +0.72 | 0.46 |
| 5 | 3.08 | 3.07 | 0.97 | +0.98 | +1.24 | +0.82 | 0.46 |

One line: the centroid is not pulled to the window centre (predicted mean 2.4 - 3.1 m, not 5 m); it is
late by +0.33 m at order 1 rising to +0.98 m at order 5, most on near surfaces, and that growing late
bias is what makes MAE rise with order. Order 1 has the smallest bias because its map is the flattest
(std 0.64 against the truth's 1.36, slope 0.27), i.e. closest to a constant near the mean range, not
because it carries more range information; the spread and slope grow up to order 3 and then stop.
Why the late bias grows with order is not established here (untested guess: a narrower beam rejects the
strong early returns arriving from other directions, so the late diffuse tail weighs more in it).

## X2 / X3 result (seed 0, recorded 12-14 07:23 KST, Mac date output; the container clock is UTC)

All six arms finished 40 epochs (exit 0), scored with `score.sh` from `best.pth`; files
`results/pair_*.json`. Test = 1200 images, 3 scenes; metric and rule as registered.

| arm | planes | test MAE (m) | val MAE (m) | val 11-90 deg placement part (m) |
|---|---|---|---|---|
| amb0 (omni) | 1 | 0.6133 | 0.6480 | 0.2199 |
| sbin8 (binaural, 4 yaws) | 8 | 0.3006 | 0.3405 | 0.1250 |
| amb1 | 4 | 0.2479 | 0.2780 | 0.1047 |
| amb3 | 16 | 0.2166 | 0.2238 | 0.0801 |
| amb5h (horizon ring) | 11 | 0.2301 | 0.2415 | 0.0845 |
| amb5 | 36 | 0.2101 | 0.2200 | 0.0780 |

Registered readings:
- R1 (amb5 vs amb1): **met**. Test difference 0.0379 m, image CI 0.0345..0.0414, scenes
  +0.0227 / +0.0809 / +0.0100 (office_4 is only just positive).
- R2 (amb5 vs sbin8): **met by the registered rule; render confound RESOLVED 12-14 16:48 KST: clean value +0.0853 m from one shared render, see 'ssyn8 result' at the end** (mark until then: RENDER CONFOUND UNRESOLVED) (review 12-14 14:39 KST: the order ladder is cut from one order-5 render, sbin8 is a separately rendered binaural file; two renders of one position correlate about 0.8, so the 0.0905 m gap contains render-to-render noise that the 0.014 m seed floor does not cover; a binaural input synthesised from the same order-5 render is being built to give the clean value). Test difference 0.0905 m, CI 0.0844..0.0967, scenes
  +0.0969 / +0.0935 / +0.0812; amb5 better on 92 % of test images.
- R3 (val placement part): **met**. 0.1250 -> 0.0780 m, 0.0470 m lower (bar 0.010 m).
- R4 (reported only): amb5 0.2101 m vs the channel-wise binaural reference ctrlw4 0.2377 / 0.2560 m.
  Not a like-for-like pair (different reader, ctrlw4 not rerun here). Note that the stacked binaural
  control (0.3006 m) is 0.045-0.063 m worse than ctrlw4, so most of the R2 margin is against a weak
  reader of the binaural input; against ctrlw4 the margin shrinks to 0.028-0.046 m, unpaired.
- X3 (amb5 vs amb5h): **not met**. Test difference 0.0200 m, CI 0.0163..0.0236, but scenes
  +0.0117 / +0.0511 / -0.0028 do not agree (office_4 opposite sign). Elevation bands, test, amb5h -> amb5:
  |lat|<30 0.3138 -> 0.2959, 30-60 0.1674 -> 0.1447, >60 0.0978 -> 0.0893. Reading by the rule:
  no supported effect of the vertical part.

Described, not registered readings:
- Ladder: 0.6133 (omni) -> 0.2479 (order 1) -> 0.2166 (order 3) -> 0.2101 (order 5). Order 3 -> 5 is
  0.0065 m (CI 0.0046..0.0085, scored after the fact as an extra pair), inside the 0.014 m floor: the gain
  is not read beyond order 3. Order 1 already beats sbin8 by 0.0527 m (CI 0.0463..0.0591, all scenes).
- sbin8 vs amb0: omni is 0.3126 m worse, all scenes.

Limits: one seed; one dataset; ideal simulated SH receiver; plane counts differ between arms; stacked
reader only. The amb5 run had stalled epochs (epoch times up to 5764 s against 204 s normal, cause not
investigated, most likely storage); training content is unaffected (deterministic, same 40 epochs), but
card time was 5.4 h for that arm. Card time used: about 15.4 h in total against the 14 GPU-h approval
(sbin8 2.0, amb0 1.9, amb3 2.1, amb5h 2.1, amb5 5.4, amb1 1.9, scoring 0.1). The registered seed-1 pair
(sbin8, amb5) is therefore NOT started; it needs about 4 GPU-h more and a new approval.

## Amendment 4 (12-14 14:40 KST, Mac date output): clean value for R2 from one render (review R1214-1)

Problem stated by review: amb1/3/5 are cut from ONE order-5 render per step, sbin8 is a separately
rendered binaural file per heading; two renders of one position correlate about 0.8. The R2 gap
(0.0905 m) therefore mixes "directional input vs binaural input" with render-to-render noise.

Arm `ssyn8`: binaural 8 channels SYNTHESISED from the same order-5 render that amb5 reads (the front
step's render only; the four headings by rotating the field, not by using the other steps' renders),
then exactly the sbin8 reader, recipe and seed 0 (`--nviews 8 --pair-feat stackall`, 40 epochs). One run,
<= 3 GPU-h; with gate and scoring <= 4 GPU-h. Clean R2 = amb5 vs ssyn8 by the same rule (difference
> 0.014 m on test, image CI lower end > 0.010 m, three test scenes agree). ssyn8 vs sbin8 is reported.
This comparison stays a motivation / upper reference, not a contribution.

Ear response. First choice is the renderer's own HRTF; it was looked for on the node that holds the data
and is not there (the renderer's built-in set is not exported with the dataset). Fallback as allowed by
the review: the ear response in the spherical-harmonic domain fitted by the sibling session
(`experiments/sph_20261214/observability.py`, Ambisonic -> ear, fitted on the 12 TRAIN scenes only).
Source and fit split are recorded in the gate file.

Gate before any training (CPU, val scenes only, fixed now):
- Quantities, per band 0.5-1, 1-2, 2-4, 4-8, 8-16 kHz: (i) correlation of the magnitude-STFT planes the
  network reads (same STFT as data_0422) between synthesised and rendered ear signals; (ii) correlation
  across samples of the interaural level difference (dB per band); (iii) sign agreement of the interaural
  lag below 1.5 kHz (cross-correlation peak).
- Noise ceiling: we do not have two binaural renders of one pose. The ceiling is the same quantity
  between two SYNTHESISED signals for the same heading from two independent renders of the same position
  (front step's render vs the target step's own render). Also quoted: the sibling's render-to-render
  coherence (0.60-0.88 at 0.5-4 kHz).
- Pass: for every band in 0.5-4 kHz, (i) for "front render -> heading k" against the rendered binaural
  of step k reaches at least 0.85 of the ceiling, averaged over headings and both ears; and the correct
  convention beats each deliberately wrong one (left/right swapped; rotation direction reversed; heading
  offset 180 degrees) by at least 0.10 in (i) or (ii) averaged over 0.5-4 kHz (the heading-0 case cannot
  separate rotation direction, so that control uses headings 90 / 270 only). (iii) is reported and must
  be above the left/right-swapped control.
- Input amplitude: mean input magnitude of ssyn8 within a factor 3 of sbin8 (same check as amendment 3).
- Gate fails -> no training; reported as "clean R2 not obtainable with this ear model".

Caveats written now: the order-5 truncation makes the synthesis inaccurate above 8 kHz (sibling: the
order-5 model explains <= 0.22 of the ear signal there). amb5 lives inside the same render and the same
order-5 information, so amb5 vs ssyn8 is fair, but if ssyn8 is worse than sbin8 the cause (truncation /
fitted ear model vs render noise) cannot be separated. The original sbin8 uses four independent renders
(four emissions); ssyn8 shares one render across the four headings.

## ssyn8 result: clean value for R2 (seed 0, recorded 12-14 16:48 KST, Mac date output; review R1214-1)

Run `ambi_ssyn8_det_s0`: same structure, recipe and seed as sbin8, 40 epochs, best val weights, about
1.9 GPU-h (cap 4). Input: binaural 8 planes synthesised from the SAME order-5 render as amb5 (front
step only, four headings by rotation, ear response fitted on the 12 train scenes; gate passed,
`results/ssyn_gate.json`). Files `results/pair_ambi_ssyn8_det_s0__ambi_amb5_det_s0.json`,
`results/pair_ambi_sbin8_det_s0__ambi_ssyn8_det_s0.json`.

| arm | test MAE (m) | val MAE (m) | val 11-90 deg placement part (m) |
|---|---|---|---|
| sbin8 (rendered binaural, four independent renders) | 0.3006 | 0.3405 | 0.1250 |
| ssyn8 (binaural synthesised from the amb5 render) | 0.2954 | 0.3274 | 0.1235 |
| amb5 | 0.2101 | 0.2200 | 0.0780 |

- **Clean R2 (amb5 vs ssyn8, same render): met.** Test difference 0.0853 m, CI 0.0799..0.0909, scenes
  apartment_2 +0.0611, frl_apartment_5 +0.1392, office_4 +0.0554 (all for amb5); val +0.1074 m
  (CI 0.1021..0.1131). The value with the separate render was 0.0905 m; the render confound was about
  0.005 m of it.
- ssyn8 vs sbin8 (synthesised vs rendered binaural): +0.0053 m for ssyn8 on test, CI -0.0014..0.0119,
  inside the 0.014 m floor; scenes disagree (apartment_2 +0.0358, frl_apartment_5 -0.0457,
  office_4 +0.0257). Val +0.0131 m (CI 0.0050..0.0214). So on average the two binaural inputs are
  equivalent for this reader, but single scenes move by 0.03-0.05 m between them.

Caveats (as registered in Amendment 4): the synthesis is order-5 truncated and inaccurate above 8 kHz;
the ear response is a fit, not the renderer's HRTF (not found on the node); sbin8 uses four independent
renders while ssyn8 shares one render across its four headings, so the per-scene differences between
them cannot be assigned to render noise vs synthesis error; one seed. Status unchanged: more channels
beating binaural is expected, this is motivation / an upper reference, not a contribution.

## Amendment 5 (2026-12-19, HQ review 12-19, priority 1; registered before any seed-1 run)

Seed-1 pair for the clean R2 contrast: `ambi_amb5_det_s1` and `ambi_ssyn8_det_s1` (`launch.sh <card> amb5 1`,
`launch.sh <card> ssyn8 1`), same recipe as seed 0, about 4 GPU-h for the pair (amb5 seed 0 stalled to 5.4 GPU-h;
cap 6 GPU-h for both). The launcher's seed guard now admits ssyn8 seed 1 for this pair only.
Reading, fixed now: the seed-0 value is +0.0853 m for amb5. The contrast is kept as a two-seed result only if seed 1
gives amb5 better than ssyn8 by at least 0.018 m on test (the measured deterministic seed spread at full pairs) AND
all three test scenes have the same sign as at seed 0. Otherwise the line stops: the contrast is reported as
"seed 0 only" and no further Ambisonic arm is run. Reported with it: the seed spread of each arm (s0 vs s1).
