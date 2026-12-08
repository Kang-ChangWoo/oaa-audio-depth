# Capture-defect randomisation fine-tune A vs control B (cycle 9, 2026-12-04)

Can the model side absorb the two capture defects that break it (cycle 8: un-deconvolved sweep excitation and a
non-decaying noise floor)? `augcapture.py` (`AUG_CAPTURE=1`, P 0.7, floor rms U[-45, -22] dB re direct, chirp length
U[0, 3] ms with probability 0.5) was applied during an 8-epoch fine-tune of `comparison/oaa_r8_fin` (lr 1e-4,
warm-up 1, paper r8 recipe otherwise); B is the matched control without augmentation. One 3090 each, 1.5 h.

Note on validation: in the s0 runs the data-module hook also augmented the validation inputs while `AUG_CAPTURE=1`
was set, so the in-training val curve of A_s0 (0.616 -> 0.358 m) measures *augmented* inputs; the clean test numbers
below are the ones to read. Fixed on 2026-12-05 (`augcapture._ACTIVE` is set per item from the dataset split, commit
6598e9b); fine-tunes are compared on `last.pth`, which for these 8-epoch runs equals `best.pth`.

Subset note (2026-12-05 audit): the every-10th-sample subset used below covers only two of the four yaw phases of
the Replica test set; the seed study (cycle 16) re-scores every run on the yaw-stratified 120-sample manifest
`../simgap_oracle_20261203/subset120_yawstrat.txt` (30 per phase), with the paper checkpoint and the prior re-measured
on the same manifest. The table below is the original every-10 measurement of s0.

Test subset (n = 120), both checkpoints evaluated with the augmentation off; f relative to the prior (0.7715):

| condition | A (augmented) | f | B (control) | f | paper ckpt |
|---|---|---|---|---|---|
| clean | 0.224 | 0.00 | 0.225 | 0 | 0.226 |
| sweep 0.5 ms (raw chirp) | **0.401** | 0.32 | 0.934 | 1.30 | 0.934 |
| sweep 3 ms | 0.886 | 1.21 | 1.084 | 1.57 | 1.082 |
| floor -30 dB | **0.423** | 0.36 | 0.702 | 0.87 | 0.700 |
| floor -20 dB | 0.846 | 1.14 | 1.027 | 1.47 | 1.027 |
| tail +6 dB | 0.333 | 0.20 | 0.401 | 0.32 | 0.405 |
| eq3dio | 0.297 | 0.13 | 0.327 | 0.19 | 0.326 |
| ear-mean | 0.434 | 0.38 | 0.464 | 0.44 | 0.462 |

Pre-registered reading: not Go (floor -20 dB f 1.14 and sweep 3 ms f 1.21 are both above 0.3) and formally the
Kill branch (either > 0.5) for "the model absorbs the defects of the captures recorded so far" -- those captures sit
at the extreme end (3 ms sweep, -20 to -27 dB floor). What the run does establish: **domain randomisation costs
nothing on clean simulation (0.224 vs 0.225) and buys large robustness at moderate defect levels** -- a 0.5 ms
excitation goes from f 1.30 to 0.32, a -30 dB floor from 0.87 to 0.36, and every other probe improves too. The
augmentation is a free addition to the recipe; it widens the acceptance band of `../capture_acceptance_20261203/`
(roughly from -40 to -30 dB floor, from 0.1 to 0.5 ms excitation) but does not replace deconvolution with the
saved source (`../simgap_oracle_20261203/`, `sweep3ms_truedeconv`: f 0.06) or recording inside the reverberation
range. A was still improving at epoch 8 (val slope -0.02 m/epoch), so a longer or stronger schedule is a plausible,
not yet tested, extension.

## Seed study (cycle 16, 2026-12-05): 3 x A vs 3 x B on the yaw-stratified subset, last.pth

`aggregate_seeds.py` over `subset120_yawstrat.txt` (paper checkpoint clean 0.2211, prior 0.7873 on the same manifest):

| | clean | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | tail +6 | tail +12 | eq3dio | ear-mean |
|---|---|---|---|---|---|---|---|---|---|
| paper ckpt | 0.2211 | 0.972 (f 1.33) | 1.127 (1.60) | 0.758 (0.95) | 1.082 (1.52) | 0.404 (0.32) | 0.688 (0.82) | 0.325 (0.18) | 0.454 (0.41) |
| A = AUG_CAPTURE fine-tune, mean +- sd of 3 seeds | 0.2274 +- 0.0007 | 0.406 +- 0.010 (0.33) | 0.929 +- 0.010 (1.25) | 0.435 +- 0.002 (0.38) | 0.869 +- 0.009 (1.14) | 0.333 +- 0.003 (0.20) | 0.531 +- 0.005 (0.55) | 0.301 +- 0.002 (0.14) | 0.434 +- 0.003 (0.38) |
| B = control fine-tune, 3 seeds | 0.2194 +- 0.0005 | 0.981 +- 0.006 (1.34) | 1.140 +- 0.002 (1.62) | 0.776 +- 0.001 (0.98) | 1.093 +- 0.004 (1.54) | 0.388 +- 0.001 (0.29) | 0.672 +- 0.001 (0.80) | 0.333 +- 0.001 (0.20) | 0.457 +- 0.003 (0.42) |
| B - A (pooled seed sd) | -0.008 (0.001) | +0.575 (0.012) | +0.210 (0.010) | +0.341 (0.002) | +0.223 (0.010) | +0.055 (0.003) | +0.141 (0.005) | +0.031 (0.002) | +0.023 (0.004) |

Held-out 1080 test samples (clean only): paper 0.2380; A 0.2375 / 0.2383 / 0.2377 (mean 0.2378); B 0.2358 / 0.2361 / 0.2366 (mean 0.2362): A - B = +0.0016, A - paper = -0.0002.

Pre-registered gate for "AUG_CAPTURE belongs in the recipe": clean(A) <= clean(B) + 0.005 AND A < B on sweep 0.5 ms,
floor -30, tail +6 with the mean difference above the seed sd. The robustness half is met by a wide margin on every
probe (differences 30-180x the seed sd); the clean half is **not** met on the subset (+0.008, itself 9x the seed sd),
while on the held-out 1080 the clean cost is +0.002 relative to the control and 0.000 relative to the paper checkpoint.
Verdict: the robustness gain replicates, the "zero clean cost" sentence of the single-seed run above is withdrawn
(the control fine-tune improves clean by 0.002-0.008 and the augmentation gives that back), and the gate as
pre-registered is not passed. Whether the augmentation enters the training recipe is decided by the 40-epoch
from-scratch run (gate C, clean judged on the held-out set), not by these fine-tunes.

Two defects found and fixed on the way (both would have corrupted the comparison): the post-job scorer used
`best.pth`, which after the validation-leak fix is the epoch-0 checkpoint for augmented runs (clean validation rises
under augmentation training) -- scoring is now on `last.pth`; and the every-10 subset covered only two yaw phases.

## Schedule / strength (A', gate B) and reverberation-gain randomisation (D), single seeds, 2026-12-05

Same manifest and scoring as the seed study (f relative to paper clean 0.2211 / prior 0.7873):

| | clean | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | tail +6 | tail +12 | eq3dio | ear-mean |
|---|---|---|---|---|---|---|---|---|---|
| A, 8 ep, P 0.7 (mean of 3) | 0.2274 | 0.406 (0.33) | 0.929 (1.25) | 0.435 (0.38) | 0.869 (1.14) | 0.333 (0.20) | 0.531 (0.55) | 0.301 (0.14) | 0.434 (0.38) |
| A' = 16 ep, P 0.9 (s0) | 0.2362 | 0.273 (0.07) | 0.517 (0.51) | 0.348 (0.20) | 0.617 (0.69) | 0.313 (0.14) | 0.466 (0.42) | 0.303 (0.12) | 0.421 (0.34) |
| D = A + `AUG_TAIL_DB=0,12`, mean +- sd of 3 seeds | 0.2275 +- 0.0007 | 0.383 +- 0.007 (0.29) | 0.873 +- 0.002 (1.15) | 0.445 +- 0.004 (0.39) | 0.916 +- 0.014 (1.23) | 0.264 +- 0.000 (0.07) | 0.329 +- 0.001 (0.19) | 0.292 +- 0.004 (0.13) | 0.444 +- 0.003 (0.39) |

- Gate B (A' lowers f on sweep 3 ms and floor -20 dB by >= 0.2 vs A): passed (0.74 and 0.45). The "extreme defects stay
  fatal" sentence above holds for the 8-epoch / P 0.7 setting only; a longer, stronger schedule lifts both extremes from
  below prior to f 0.5-0.7 at a clean cost of +0.015 (7 %). Epochs and probability were changed together; a
  disentangling run (8 ep, P 0.9) is queued. Validation (clean) rises monotonically through all 16 epochs, which is
  why fine-tunes are scored on `last.pth`.
- Gate D (tail +12 dB f at least 0.3 below the paper checkpoint's 0.81-0.82, clean cost <= 0.01): **passed with 3 seeds**
  (f 0.19, clean +0.006; A - D on tail +12 / +6 dB = 0.202 / 0.069 against a pooled seed sd of 0.005 / 0.003). Adding a
  random 0-12 dB tail gain to the capture-defect randomisation moves the reverberation tolerance line of
  `../reverb_gap_20261204/` (f 0.3 at +5.5 dB for the paper model) to beyond +12 dB; the price is a small loss on the
  floor probes and ear-mean (2-3 seed sd) and the extreme defects stay at prior level. Report and result files:
  `REPORT_cycle16D_20261205.md`, `results/cycle16D/` (score jsons of the 3 D and 3 A seeds, the paper checkpoint and
  the prior on the same manifest, and the aggregate). The checker's D3 threshold in `../capture_acceptance_20261203/`
  is therefore model-dependent: with this fine-tune a room at about -20 dB (60 ms level) is inside the usable range.

## Augmentation ordering (`AUG_CAPTURE_V2`, audit item 8), 2026-12-05

V2 applies the tail gain before the excitation convolution and starts the floor after the smeared direct response.
One 8-epoch seed (P 0.7, same recipe as A): clean 0.2285, sweep 0.5 ms 0.416, sweep 3 ms 0.931, floor -30 0.434,
floor -20 0.849, tail +12 0.527 -- identical to the V1 seeds (0.2274 / 0.406 / 0.929 / 0.435 / 0.869 / 0.531) within
the seed sd on every probe. The ordering does not matter for these probes; V1 stays the default and the two further
V2 seeds were dropped from the queue in favour of the E2 runs (recorded as a deviation in the pre-registration).

## Architecture generality: BatVision A vs B, 3 seeds each (cycle 17a, 2026-12-05)

`comparison/bat_r8_fin` fine-tuned for 8 epochs (lr 4e-4 = paper 2e-3 / 5, warm-up 1, batch 48) with the same
AUG_CAPTURE V1 settings (A) or without (B); scored on the yaw-stratified subset with BatVision's own baselines
(clean 0.2512, prior 0.7873); f relative to those.

| | clean | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | tail +6 | tail +12 | eq3dio | ear-mean |
|---|---|---|---|---|---|---|---|---|---|
| paper BatVision | 0.2512 | 0.740 (0.91) | 1.271 (1.90) | 1.010 (1.41) | 1.222 (1.81) | 0.527 (0.51) | 0.788 (1.00) | 0.345 (0.17) | 0.640 (0.72) |
| B = control fine-tune, 3 seeds | 0.2509 +- 0.0004 | 0.755 +- 0.002 (0.94) | 1.268 +- 0.001 (1.90) | 1.015 +- 0.004 (1.43) | 1.209 +- 0.004 (1.79) | 0.525 +- 0.003 (0.51) | 0.778 +- 0.001 (0.98) | 0.355 +- 0.001 (0.19) | 0.658 +- 0.001 (0.76) |
| A = AUG_CAPTURE fine-tune, 3 seeds | 0.2817 +- 0.0027 | 0.302 +- 0.002 (0.09) | 0.400 +- 0.005 (0.28) | 0.449 +- 0.002 (0.37) | 0.724 +- 0.015 (0.88) | 0.353 +- 0.004 (0.19) | 0.527 +- 0.005 (0.51) | 0.368 +- 0.004 (0.22) | 0.664 +- 0.006 (0.77) |
| B - A (pooled seed sd) | -0.031 (0.003) | +0.453 (0.002) | +0.868 (0.005) | +0.567 (0.005) | +0.485 (0.016) | +0.173 (0.005) | +0.252 (0.005) | -0.013 (0.004) | -0.006 (0.006) |

Held-out 1080 clean: paper 0.2754, B 0.2772 / 0.2771 / 0.2766 (mean 0.2770), A 0.2962 / 0.2970 / 0.2969 (mean 0.2967): A - B = +0.0197.

Pre-registered reading (cycle 17a): the robustness half of the gate is met by a wide margin -- the augmentation lifts
BatVision on every capture-defect probe, including the extremes that the 8-epoch OAA fine-tune could not reach
(sweep 3 ms f 1.90 -> 0.28, floor -20 dB 1.81 -> 0.88) -- but the clean half fails (+0.031 on the subset, +0.020 on the
held-out set, against a 0.005 bar). So the robustness gain is architecture-general and the clean cost is model-specific
(OAA 3 %, BatVision 12 % for the same 8-epoch recipe); "the augmentation is free" holds for neither model.

## Full recipe from scratch (gate C), seed 0, 2026-12-05

Paper r8 recipe (40 epochs, lr 5e-4, warm-up 8, batch 3 x 11) with AUG_CAPTURE V1 (P 0.7) from scratch, scored on
`last.pth`:

| | clean (subset) | clean (held-out 1080) | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | tail +12 |
|---|---|---|---|---|---|---|---|
| paper checkpoint (same recipe, no augmentation) | 0.2211 | 0.2380 | 0.972 (1.33) | 1.127 (1.60) | 0.758 (0.95) | 1.082 (1.52) | 0.688 (0.82) |
| 40 ep from scratch + augmentation | 0.2452 | 0.2539 | 0.261 (0.03) | 0.294 (0.09) | 0.321 (0.14) | 0.544 (0.55) | 0.575 (0.61) |

Gate C (held-out clean <= paper + 0.005 and sweep 0.5 ms f <= 0.4): the clean half fails by 0.016 (Kill branch: the
augmentation stays a fine-tuning tool, the paper recipe is not replaced), while the robustness half is the strongest of
the study -- the 3 ms sweep, the actual excitation of the real captures, is almost fully absorbed. Across the four
operating points (8 ep P 0.7, 16 ep P 0.9, 40 ep from scratch) robustness and clean cost move together
(sweep 3 ms f 1.25 -> 0.51 -> 0.09; subset clean cost +0.006 -> +0.015 -> +0.024): a continuous trade-off with no free
region outside the lightest fine-tune. Removing that cost is the method question of cycle 19 (`--paired-clean`,
`--consist-w`).

Disentangling run A'' (8 ep, P 0.9, seed 0): clean 0.2316, sweep 0.5 ms 0.359 (0.23), sweep 3 ms 0.898 (1.20), floor -30
0.408 (0.32), floor -20 0.800 (1.02), tail +12 0.517 (0.51). Against A (1.25 / 1.14 on the two extremes) the gain is 0.05 /
0.12 in f, below the 0.2 bar, so A''s extreme-defect gains come from the longer schedule, not from the higher
augmentation probability; P 0.9 buys a little on the moderate probes at +0.004 clean.

Measured real-capture stack (`sweep3ms_floor20`, the two defects of the recorded captures together, stratified subset):
paper 1.183 (f 1.70), A 1.049 (1.46), D 1.042 (1.45), A' 0.675 (0.80), 40 ep from scratch 0.426 (0.36). Only the
from-scratch model brings the real stack to a third of the prior error -- the closest simulated evidence that the
recorded captures become usable with capture-defect randomisation, at the 11 % clean cost above.

## Component ablation on BatVision (cycle 18 T2, 3 seeds per arm, 2026-12-05)

| | clean | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | tail +12 |
|---|---|---|---|---|---|---|
| control | 0.2509 +- 0.0004 | 0.755 | 1.268 | 1.015 | 1.209 | 0.778 |
| sweep only (floor off) | 0.2659 +- 0.0011 (+0.015) | 0.307 | 0.352 | 0.724 | 0.918 | 0.635 |
| floor only (sweep off) | 0.2675 +- 0.0012 (+0.017) | 0.676 | 1.174 | 0.411 | 0.783 | 0.668 |
| both (A, cycle 17a) | 0.2817 +- 0.0027 (+0.031) | 0.302 | 0.400 | 0.449 | 0.724 | 0.527 |

The clean cost splits almost exactly in half and adds up (0.015 + 0.017 = 0.032 vs 0.031 for both); each component buys
its own robustness in full on its own (and slightly more than in combination), with an asymmetric cross-effect: the
sweep augmentation also halves the floor error, the floor augmentation barely touches the sweep error. Neither
component is "the" cost carrier, so the cost cannot be removed by dropping a component without losing that axis; it
behaves like a tax proportional to the breadth of the augmented distribution, which is why cycle 19 attacks the training
objective (clean-anchored loss) rather than the augmentation.

## Augmentation-probability scan on BatVision (cycle 18 T1, 3 seeds per P, 2026-12-06) -- WIN 2

| P | clean (vs control 0.2509) | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | tail +12 |
|---|---|---|---|---|---|---|
| 0 (control) | 0.2509 | 0.755 | 1.268 | 1.015 | 1.209 | 0.778 |
| 0.1 | 0.2538 +- 0.0007 (+0.003) | 0.336 (f 0.15) | 0.773 | 0.544 (0.54) | 0.831 | 0.617 |
| 0.2 | 0.2569 +- 0.0008 (+0.006) | 0.318 | 0.623 | 0.510 | 0.793 | 0.596 |
| 0.35 | 0.2611 +- 0.0005 (+0.010) | 0.321 | 0.516 | 0.485 | 0.750 | 0.564 |
| 0.5 | 0.2667 +- 0.0010 (+0.016) | 0.320 | 0.450 | 0.460 | 0.742 | 0.549 |
| 0.7 (A) | 0.2817 +- 0.0027 (+0.031) | 0.302 | 0.400 | 0.449 | 0.724 | 0.527 |

Pre-registered gate (clean <= control + 0.005, sweep 0.5 ms f <= 0.5, floor -30 f <= 0.7, 3 seeds): met at P 0.1 and
only there (P 0.2 misses the clean bar by 0.001). On the validation manifest P 0.1 is at 0.290 against the paper
checkpoint's 0.293 clean, with sweep 0.5 ms 0.66 -> 0.34 and floor -30 0.93 -> 0.54. The clean cost grows smoothly with
P while the sweep 0.5 ms robustness saturates already at P 0.1-0.2 (0.336 -> 0.302); floor -30 (0.544 -> 0.449) and the
extreme defects (sweep 3 ms 0.77 -> 0.40) keep improving with P. So a near-free operating point exists for the sweep
axis and for most of the floor gain, and the rest of the floor gain and the extremes are paid for. Result files: `results/cycle18_bat/` (all P-scan, component and control seeds, BatVision baselines,
aggregates).

## Validation-split check (yaw-stratified 120 val samples, `--split val`, 2026-12-06)

| | clean | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | tail +12 |
|---|---|---|---|---|---|---|
| paper checkpoint | 0.2543 | 0.946 | 1.048 | 0.748 | 1.044 | 0.685 |
| control fine-tune (3) | 0.2567 | 0.950 | -- | 0.763 | -- | 0.667 |
| A, 8 ep P 0.7 (3) | 0.2573 | 0.448 | -- | 0.448 | -- | -- |
| D, A + tail gain (3) | 0.2578 | 0.420 | -- | 0.455 | -- | 0.328 |
| A'', 8 ep P 0.9 | 0.2607 | 0.405 | 0.835 | 0.426 | 0.794 | 0.498 |
| A', 16 ep P 0.9 | 0.2669 | 0.310 | 0.525 | 0.377 | 0.629 | 0.447 |
| 40 ep from scratch | 0.2692 | 0.264 | 0.298 | 0.352 | 0.547 | 0.508 |

Same ordering as on the test slice with smaller clean gaps: the 8-epoch fine-tunes cost +0.001 (A, D) against the
control on validation, 16 epochs +0.010, 40 epochs from scratch +0.015 against the paper checkpoint; the gate-D result
(tail +12 dB 0.667 -> 0.328) holds on validation at no clean cost.

OAA component test (seed 0, 8 ep, P 0.7): sweep-only clean 0.2230 (+0.004 vs control 0.2194), sweep 0.5 ms 0.385 (f 0.29),
floor -30 0.649; floor-only clean 0.2236 (+0.004), sweep 0.5 ms 0.977, floor -30 0.433 (f 0.37); both together +0.008.
The same 50/50 additive split as on BatVision; the band-based guess that the sweep would carry OAA's cost was wrong.

16-epoch P 0.9 point, 3 seeds (2026-12-06, `tradeoff_16ep/`): test clean 0.2364 +- 0.0009 (+0.017 vs control), sweep 3 ms
0.556 (f 0.59; seeds 0.517 / 0.550 / 0.601), floor -20 0.610 (f 0.69); validation clean 0.2674 (+0.011 vs control 0.2567),
sweep 3 ms 0.549 +- 0.040 (f 0.58), floor -20 0.626 (f 0.74). The extreme-defect point of the curve is reproducible in clean
cost and floor, with the largest seed spread of any operating point on the 3 ms sweep.

40-epoch from-scratch point, 3 seeds (2026-12-07, `tradeoff_40ep/`): test clean 0.2501 +- 0.0080 (seeds 0.2452 / 0.2458 /
0.2593; +0.031 vs the paper checkpoint), sweep 3 ms 0.298 (f 0.14), floor -30 0.338 (f 0.21), floor -20 0.552 (f 0.59); validation
clean 0.2692 +- 0.0008 (+0.015 vs paper 0.2543), sweep 3 ms 0.313 (f 0.12), floor -20 0.559 (f 0.60). The test-slice spread comes
from seed 2 alone; on the validation manifest the three seeds agree to 0.001. Caveat on the cost: the comparison point is the
single, seed-selected paper checkpoint (its from-scratch recipe has no other seeds; `comparison/nonselected/oaa_r8_fe_s*` use a
different recipe), so two matched no-augmentation from-scratch seeds are queued (`ctrl40_s1/s2`) and the 40-epoch cost will be
re-stated as mean(aug) - mean(control seeds) once they land.
Held-out 1080 clean (all 3 test scenes, `tradeoff_40ep/heldout1080/`): 0.2610 +- 0.0077 over the 3 seeds (paper checkpoint 0.2380,
seeds 0.2539 / 0.2600 / 0.2693), i.e. +0.023 against the single paper checkpoint; the pre-registered gate C bar (paper + 0.013)
stays missed on every seed.

## E2 deployment-recipe candidate (cycle 17 addendum 2): 16 ep, P 0.9, + tail gain 0-12 dB, 3 seeds, 2026-12-07 -- gate missed on floor -20 only

`results/cycle17_E2/`. Pre-registered gate: (1) tail +12 f <= 0.25 AND sweep 3 ms f <= 0.6 AND floor -20 f <= 0.75, (2) clean <= paper + 0.02,
(3) (paper - E2) > seed sd on every probe. Test slice, 3-seed means (sd): clean 0.2358 (0.0006; +0.016 vs control, same as the 16-ep
point without tail), sweep 0.5 ms f 0.08, sweep 3 ms 0.344 (0.005; f 0.22 -- the 16-ep point without tail: 0.556, f 0.59), floor -30
f 0.25, floor -20 0.694 (0.024; f 0.84 -- without tail 0.610, f 0.69), tail +12 0.250 (0.001; f 0.05 -- without tail 0.474).
Validation: clean 0.2646 (+0.008 vs control 0.2567), sweep 3 ms f 0.23, floor -30 f 0.30, floor -20 f 0.90, tail +12 f 0.03.
Verdict: (2) and (3) pass; (1) fails on floor -20 alone (0.84 / 0.90 vs the 0.75 bar) -> the pre-registered reading is "the two
augmentations interfere on one axis": tail-gain randomisation buys the reverberation axis and, unexpectedly, the 3 ms sweep
(f 0.59 -> 0.22 at equal clean cost), and gives back part of the -20 dB floor robustness. Kill criteria (sweep 0.5 ms / floor -30 /
tail +6 worse than the 16-ep point by >= 0.1 in f) are not triggered. Not a Go; recorded as the deployment candidate with its one
weak axis.

## Cross-dataset A/B on Matterport3D (cycle 20): 4-ep fine-tune of the MP3D checkpoint, seed 0, 2026-12-07 -- not general on the sweep axis

`results/cycle20_mp3d/` (scores on the MP3D yaw-stratified 120-sample test/val subsets; baseline = MP3D paper checkpoint
clean 0.7244 / prior 1.2819 on the test subset). Pre-registered gate: augmentation arm lower than control by >= 0.3 in f on sweep
0.5 ms AND floor -30, clean cost <= 0.02.

| arm (4 ep, lr 1e-4) | clean test | sweep 0.5 ms f | sweep 3 ms f | floor -30 f | floor -20 f | tail +12 f |
|---|---|---|---|---|---|---|
| control | 0.698 | 1.61 | 1.29 | 0.76 | 1.13 | 0.30 |
| CDR P 0.7 | 0.750 (+0.052) | 1.71 | 0.82 | 0.34 | 0.75 | 0.36 |

Floor robustness transfers (-0.42 in f at -30 dB, -0.38 at -20 dB) and the 3 ms sweep improves (-0.47), but the 0.5 ms sweep gets
*worse* (+0.10) and the clean cost is +0.052 (7 %, bar 0.02); validation shows the same pattern (clean +0.033, sweep 0.5 ms worse,
floor and 3 ms better). Single seed, 4 epochs. Verdict: Kill for "the augmentation effect is dataset-general" as pre-registered;
the floor axis generalises, the short-sweep axis does not at this budget, and the cost is larger on MP3D. Recorded as a scope limit.

## 40-epoch point: matched no-augmentation control seeds -- best.pth re-scoring (2026-12-08, `results/tradeoff_40ep/best_ckpt/`)

All five from-scratch runs re-scored with their within-run validation-selected `best.pth` (the paper checkpoint's policy). The
validation-120 numbers of best.pth are optimistic for every from-scratch run (best.pth is selected on the full validation split,
which contains the 120 validation items), so the matched comparison is read on the test slice, which no selection touched.

| run (40 ep from scratch, paper recipe) | clean test | sweep 0.5 ms | sweep 3 ms | floor -30 | floor -20 | clean val-120 (selection-biased) |
|---|---|---|---|---|---|---|
| paper checkpoint (seed 0, selected) | 0.2211 | 0.972 | 1.127 | 0.758 | 1.082 | 0.2543 |
| control seed 1 | 0.2613 | 0.941 | 1.168 | 0.840 | 1.091 | 0.2466 |
| control seed 2 | 0.2726 | 0.883 | 1.211 | 0.788 | 1.266 | 0.2613 |
| CDR seeds 0 / 1 / 2 | 0.2440 / 0.2458 / 0.2593 | 0.270 (f 0.09) | 0.294 (f 0.13) | 0.342 (f 0.21) | 0.553 (f 0.59) | 0.2310 / 0.2340 / 0.2407 |

Pre-registered rule (2026-12-07): cost = mean(CDR seeds) - mean(control seeds incl. the paper checkpoint). Test slice:
0.2497 - 0.2517 = -0.002 (none); against the two unselected control seeds alone the CDR seeds are 0.017 better (0.2497 vs
0.2669, pooled sd 0.008). The paper checkpoint's test value (0.2211) is a favourable seed on this slice: its validation value
(0.2543) is ordinary among the control seeds (0.2466 / 0.2613). Consequence for the trade-off curve: the "40-ep clean cost
+0.015 to +0.026" measured against the single paper checkpoint was a seed-selection artefact; against matched controls the
full-recipe CDR point absorbs the extreme defects (sweep 3 ms f 0.13, floor -20 f 0.59) at no measurable clean cost. The gate-C
verdict is restated here with the control seeds' held-out 1080 clean (last.pth for every from-scratch run except the paper
checkpoint, which only exists as best.pth): paper 0.2380, control seeds 0.2698 / 0.2797, CDR seeds 0.2539 / 0.2600 / 0.2693.
Gate C as pre-registered (CDR <= paper + 0.013 = 0.251) stays missed (CDR mean 0.2610); against the matched control mean
including the paper checkpoint (0.2625) the cost is -0.0015, and against the unselected control seeds alone
(0.2747) the CDR seeds are 0.014 m better. Held-out numbers are in `tradeoff_40ep/heldout1080/`.

## 40-epoch point: matched no-augmentation control seeds (pre-registered 2026-12-07) -- interim with last.pth

`ctrl40_s1/s2` = the paper recipe from scratch, AUG_CAPTURE=0, seeds 1-2 (seed 0 = the paper checkpoint). Test clean 0.2613 / 0.2726,
validation 0.2629 / 0.2882 (last.pth) against the paper checkpoint's 0.2211 / 0.2543: the paper checkpoint is a *selected* seed and the
unselected seeds of its own recipe spread by 0.03-0.04 m. Pre-registered rule for the 40-ep augmentation point: cost = mean(aug40 s0-2)
- mean(control {paper, s1, s2}) on validation. With last.pth: 0.2692 - 0.2685 = +0.0007, i.e. no cost within seed noise. Both
arms are being re-scored with their validation-selected best.pth (the paper checkpoint is a best.pth) before this number is final;
held-out 1080 clean for the control seeds is also being scored. The gate-C verdict ("Kill: +0.016 > paper + 0.013") will be restated
against the control mean.

## Clean-anchoring at the costly operating point (cycle 22), OAA 16 ep P 0.9, seed 0, 2026-12-07 -- Kill

`--paired-clean --consist-w 1.0` on the 16-epoch P 0.9 recipe (`results/cycle22_anchored16/`), against the three unanchored
16-epoch seeds and the fine-tune control (val clean 0.2567):

| | clean val (cost) | sweep 3 ms val (f) | floor -20 val (f) | clean test (cost) | sweep 3 ms test (f) |
|---|---|---|---|---|---|
| 16 ep P 0.9, 3 seeds | 0.2674 (+0.0107) | 0.549 +- 0.040 (0.58) | 0.626 (0.74) | 0.2364 (+0.017) | 0.556 (0.59) |
| + clean-anchored, seed 0 | 0.2646 (+0.0079) | 0.600 (0.69) | 0.616 (0.72) | 0.2301 (+0.011) | 0.610 (0.69) |

Pre-registered Go needed val clean <= 0.2617 and sweep 3 ms f <= 0.6: both missed; the clean value sits on the Kill bar
(>= 0.2642, i.e. the cost shrank by only 26 %) and the 3 ms sweep robustness moved back by 1.3 sd of the unanchored seeds.
Reading: the clean cost of the extreme-defect operating point is a representation shift that scales with exposure (epochs x P)
and is not the dilution of clean supervision that anchoring fixes at 8 epochs on BatVision. Clean-anchoring therefore stays a
small-cost-regime tool (BatVision, 8 ep); the extreme-defect points are reported as a trade-off curve with their cost.

## Clean-anchored training (cycle 19), BatVision 3 seeds per arm, 2026-12-06 -- WIN 2

`--paired-clean` adds the GT loss on the same item's clean view (AUG_PAIRED=1 emits it), `--consist-w 1.0` adds a masked
L1 between the augmented and the (detached) clean prediction. Same fine-tune recipe as A (8 ep, P 0.7, lr 4e-4).
Full tables (test slice and validation manifest): `results/cycle19_bat/summary_table.md`.

| arm | clean test (vs control) | clean val (vs control) | sweep 3 ms test / val | floor -30 test / val |
|---|---|---|---|---|
| control | 0.2509 | 0.2928 | 1.268 / 1.114 | 1.015 / 0.934 |
| plain augmentation P 0.7 | 0.2817 (+0.031) | 0.3069 (+0.014) | 0.400 / 0.406 | 0.449 / 0.431 |
| paired | 0.2653 (+0.014) | 0.2935 (+0.001) | 0.438 / 0.435 | 0.463 / 0.467 |
| paired + consistency | 0.2645 (+0.014) | 0.2921 (-0.001) | 0.413 / 0.412 | 0.452 / 0.453 |

Clean-anchoring removes the clean cost on validation and halves it on the test slice while keeping most of the robustness
of the full-strength augmentation (slightly worse than plain P 0.7 on the floor and tail probes: floor -30 0.452-0.463
vs 0.449 test, 0.453-0.467 vs 0.431 val; tail +12 0.557-0.569 vs 0.527; sweep 3 ms 0.413-0.438 vs 0.400; all far below
the control). Against the P-scan at about the same clean cost it keeps much more extreme-defect robustness than P 0.35
(sweep 3 ms 0.41-0.44 vs 0.52, floor -30 0.45-0.46 vs 0.49), while P 0.5 (cost +0.016) is slightly better on tail +12 and
eq3dio; so the curve shifts on the sweep and floor axes, not uniformly on every probe.

OAA, 3 seeds per arm (2026-12-06, `results/cycle19_oaa/`, aggregates `aggregate_c19oaa_<arm>_<split>.json`):

| arm | clean test (vs control 0.2194) | clean val (vs control 0.2567) | sweep 0.5 ms f test / val | floor -30 f test / val |
|---|---|---|---|---|
| plain augmentation P 0.7 | 0.2274 (+0.008) | 0.2573 (+0.0006) | 0.33 / 0.38 | 0.38 / 0.38 |
| paired | 0.2229 (+0.0035) | 0.2577 (+0.0010) | 0.41 / 0.47 | 0.41 / 0.41 |
| paired + consistency | 0.2250 (+0.0056) | 0.2567 (+0.0000) | 0.36 / 0.40 | 0.38 / 0.39 |

Neither OAA arm meets the pre-registered gate (val clean <= control + 0.005, sweep 0.5 ms f <= 0.40, floor -30 f <= 0.45):
paired gives sweep robustness back (val f 0.47); paired + consistency sits on every bar without clearing it (val sweep f
0.402, test clean +0.0056). The reason is that OAA has almost no clean cost to remove once it is measured away from the
120-sample test slice: plain P 0.7 costs +0.0006 on the validation manifest and +0.0017 on the held-out 1080 test samples
(control 0.2362 vs 0.2378), i.e. within one to two seed sd, so the three OAA arms coincide on clean and the anchored arms are
equal or slightly worse on the probes. Clean-anchoring therefore pays off where the cost is large (BatVision, +0.014 on val
-> 0) and is a no-op on OAA at 8 epochs; the extreme-defect probes (sweep 3 ms f 1.2-1.3, floor -20 f 1.2) are unchanged by
anchoring on both architectures. Whether anchoring helps at the costly extreme-defect operating points (16 ep P 0.9, val cost
+0.010) is the next test (cycle 22, one OAA seed).

Held-out 1080 clean (all 3 test scenes, `results/cycle19_oaa/heldout1080/`): the small OAA cost that survives on the full test set is
removed by anchoring, within seed noise.

| arm | held-out 1080 clean MAE (3 seeds) | vs control |
|---|---|---|
| control | 0.2362 ± 0.0004 | +0.0000 |
| plain P 0.7 | 0.2378 ± 0.0004 | +0.0016 |
| paired | 0.2360 ± 0.0004 | -0.0002 |
| paired + consistency | 0.2368 ± 0.0007 | +0.0006 |
| paper checkpoint | 0.2380 | +0.0018 |


OAA low-P transfer (cycle 18 T1-OAA, 3 seeds per P, 2026-12-06): P 0.1 clean 0.2201 (+0.0007 vs control), sweep 0.5 ms
0.652 (f 0.76), floor -30 0.553 (f 0.59); P 0.2 clean 0.2208 (+0.0014), sweep 0.5 ms 0.597 (f 0.66), floor -30 0.519
(f 0.53). The clean cost vanishes but the sweep criterion (f <= 0.5) is missed at both P, so the near-free low-P region
is BatVision-specific: OAA recovers floor robustness cheaply and sweep robustness only with full-strength exposure
(P 0.7, f 0.33). OAA's route to a cost-free operating point is the clean-anchored objective (cycle 19).
