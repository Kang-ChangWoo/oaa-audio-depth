# Sim-to-real gap oracle at test time (2026-12-03)

Bound how much each *measured* real-recording deviation can cost the paper checkpoints, by injecting it into
simulated test IRs (no training). Companion to `../realdata_rotoracle_20261203/` (which showed that zero-shot
real-data panoramas do not follow the rig).

- `simgap_oracle.py`: one (checkpoint, condition) per call, CPU-capable; `aggregate.py`: table + figure.
- Subset: Replica off3 test, every 10th sample (n = 120). Sanity: clean subset MAE 0.2259 (OAA) / 0.2641
- Subset, 2026-12-05 audit: the every-10th manifest covers only two of the four yaw phases of the test set, so the
  seed study (cycle 16) uses `--subset subset120_yawstrat.txt` (120 indices, 30 per yaw phase). The paper checkpoint
  on that manifest: clean 0.2211, sweep0.5ms 0.9717, sweep3ms 1.1272, floor30 0.7582, floor20 1.0818, tail6db 0.4040,
  tail12db 0.6879, eq3dio 0.3252, earmean 0.4538; prior 0.7873 (every-10: 0.2259 / 0.9343 / 1.0820 / 0.7000 / 1.0269 /
  0.4046 / 0.6673 / 0.3262 / 0.4619; prior 0.7715). All tables below are the every-10 measurement unless stated; the
  refactor reproduces the every-10 sweep0.5ms value bitwise (0.9343143). The random conditions (floor*, noise, eqrand6,
  chanshuffle2) now draw their randomness from the dataset index, so their every-10 numbers in this README are not
  bit-comparable with re-runs of the refactored script (same distribution, different draws); sweep/tail/lp/eq3dio/
  earmean/selfdeconv are deterministic and unchanged. Output file names do not encode the manifest, so score different
  manifests into different directories (the subset name is stored inside each json and checked by aggregate_seeds.py).
  (BatVision) vs full-test 0.2368 / 0.2732 -- within 5 %, so the subset is representative.
- Baselines: `prior` = train-mean depth map (0.7715 m); `chanshuffle` = the 8 channels permuted (negative control).
- Degradation fraction f = (MAE_cond - MAE_clean) / (MAE_prior - MAE_clean); f = 1 means "as bad as no model".

Measured parameters (3Dio 8-mono ring, 2026-10-23 clips, after the training alignment/normalisation): noise floor
0.0076 x peak (sim 0.0011), tail/direct energy 0.89 (sim 0.62, hence x1.4), direct-pulse width 0.20 ms (sim 0.07).
The September rig had tail/direct ~10 (x9). The measured direct-pulse spectrum is broadband to ~20 kHz, so the
low-pass conditions are a *bandwidth sensitivity sweep*, not a measured gap; lp3k and `combo` (which contains it)
are stress tests.

| condition | OAA-CNN MAE | f | BatVision MAE | f |
|---|---|---|---|---|
| clean | 0.226 | 0 | 0.264 | 0 |
| noise 0.0076 | 0.294 | 0.12 | 0.373 | 0.21 |
| lp10k | 0.293 | 0.12 | 0.751 | 0.96 |
| lp6k | 0.324 | 0.18 | 1.047 | 1.54 |
| lp3k (stress) | 0.506 | 0.51 | 1.200 | 1.84 |
| tdr x1.4 (3Dio) | 0.247 | 0.04 | 0.285 | 0.04 |
| tdr x9 (Sept rig, stress) | 0.572 | 0.63 | 0.726 | 0.91 |
| ear-mean (no interaural level cue) | 0.462 | 0.43 | 0.618 | 0.70 |
| combo2 = noise + lp10k + tdr1.4 (realistic 3Dio stack) | 0.427 | 0.37 | 0.713 | 0.88 |
| combo = noise + lp3k + tdr1.4 (stress) | 0.535 | 0.57 | 1.201 | 1.85 |
| combo + hp200 | 0.693 | 0.86 | 1.191 | 1.83 |
| hp200 on clean | 0.380 | 0.28 | 0.269 | 0.01 |
| channel shuffle (negative control) | 0.505 | 0.51 | 0.604 | 0.67 |

## Reading

1. **The realistic 3Dio-level amplitude deviations are individually minor for OAA** (f <= 0.12 each) and modest for
   BatVision except bandwidth; BatVision collapses to prior level already at a 10 kHz low-pass (f 0.96) and *below*
   prior at 6 kHz -- it reads content above 10 kHz, which real speakers/mics reproduce differently. OAA keeps
   f <= 0.18 down to 6 kHz.
2. **The interaural level cue is the largest single realistic factor** for both models (OAA f 0.43, BatVision 0.70):
   removing it costs OAA twice what the noise floor costs. Both models were trained with a head-related binaural
   renderer; the real rigs are either a mono ring (no interaural cue at all) or a 3Dio head-less pinna pair.
3. **hp200 is not free for OAA**: on clean simulation it costs f 0.28 (0.226 -> 0.380), and on the stress combo it
   makes things worse (0.535 -> 0.693). The earlier "hp200 recommendation" came from agreement metrics that
   `../realdata_rotoracle_20261203/` showed are not evidence of geometry. BatVision is insensitive to hp200.
4. **Channel shuffle (corrected in cycle 7)**: the single fixed permutation used here (f 0.51 / 0.67) was a weak
   control -- a fixed relabelling still presents the same four binaural pairs. A per-sample derangement of the
   yaw pairs with random L/R swaps (`chanshuffle2`) sends both models to prior level (OAA 0.784, BatVision 0.792,
   f ~ 1.0): the simulation gain depends entirely on the channel-to-pose assignment. See
   `../structure_oracles_20261203/` for the GT-only oracles that put this in context.
5. **The realistic stack interacts super-additively**: combo2 (noise + lp10k + tdr x1.4) costs OAA f 0.37 although
   the three factors sum to 0.28. So the measured amplitude gap is not negligible for OAA -- roughly a third of the
   way to "no model" -- but it does not reach the pre-registered 0.5 threshold either.

Pre-registered verdict (criteria written before the numbers): neither the "amplitude gap explains it" branch
(needs a single measured factor with f >= 0.25; none) nor the "binaural contract alone" branch (needs ear-mean
f >= 0.5) is met cleanly; the interaural cue is the dominant measured factor and is followed up in
`../binaural_contract_20261203/`.

## Addendum: source/microphone colouration and the standardization remedy (cycle 4)

| condition | OAA MAE | f | BatVision MAE | f |
|---|---|---|---|---|
| eq3dio: measured sim->3Dio magnitude ratio (+-10 dB), same curve on all channels | 0.326 | 0.18 | 0.366 | 0.20 |
| eqrand6: random smooth EQ, +-6 dB per sample | 0.266 | 0.07 | 0.298 | 0.07 |
| std: per-sample per-frequency standardization to train statistics (the `--spec-standardize` remedy), on clean | 0.327 | 0.19 | 0.384 | 0.24 |
| eq3dio_std / eqrand6_std | = std | 0.19 | = std | 0.24 |

A channel-uniform colouration costs the models little (f 0.07-0.20), so colouration is not the bottleneck either.
Per-frequency standardization removes any channel-uniform EQ exactly (the *_std rows coincide with `std` by
construction) but itself costs as much as the measured colouration, so it is not a free remedy. Pre-registered
reading: colouration hypothesis rejected (eqrand6 f < 0.15), standardization not recommended (f_std > 0.1).

## Addendum: the two capture defects, injected into simulation (cycle 8)

The real captures differ from the training contract in two ways that cycles 1-4 had not tested: the excitation
is a ~3 ms sweep whose response was never deconvolved, and the tail does not decay (a flat floor at about
-20 dB re direct from 1 m on). Each injected alone into clean simulated IRs:

| condition | OAA MAE | f | BatVision MAE | f |
|---|---|---|---|---|
| sweep3ms: convolve with a 3 ms linear chirp (0.5-20 kHz), pair peak-normalised | 1.082 | 1.57 | 1.213 | 1.87 |
| floor25: white noise from sample 97 on, -25 dB re direct | 0.952 | 1.33 | 1.077 | 1.60 |
| floor20 | 1.027 | 1.47 | 1.174 | 1.79 |
| floor15 | 1.056 | 1.52 | 1.256 | 1.95 |
| sweep3ms + floor20 (the measured real stack) | 1.133 | 1.66 | 1.280 | 2.00 |
| floor30 / floor35 / floor40 | 0.700 / 0.445 / 0.329 | 0.87 / 0.40 / 0.19 | 0.968 / 0.692 / 0.420 | 1.39 / 0.84 / 0.31 |

Either defect alone pushes both models *below the train-mean prior* (f > 1): the models then predict far
surfaces everywhere (mid-band error ~3 m, far-band ~6 m), which is the pattern seen on the real captures. This
is sufficient to explain the real-data failure without any appeal to the models, and it gives checks A/B
(direct width, near band) and D (decay) of `../capture_acceptance_20261203/` their quantitative basis. Note that
a floor at -25 dB is already fatal, so the acceptance target for the near band / floor has to be at least as
strict as the simulation's own floor (about -31 dB); the floor30/35/40 rows locate the tolerance: OAA needs the floor at or below -40 dB re direct to stay within f 0.2, BatVision even lower; the real captures sit at about -20 dB, i.e. 20 dB short.

## Addendum: excitation-length tolerance (cycle 11)

| un-deconvolved excitation (linear chirp 0.5-20 kHz) | OAA MAE | f | BatVision MAE | f |
|---|---|---|---|---|
| 0.5 ms | 0.934 | 1.30 | 0.709 | 0.88 |
| 1 ms | 1.040 | 1.49 | 0.937 | 1.33 |
| 2 ms | 1.087 | 1.58 | 1.122 | 1.69 |
| 3 ms (cycle 8) | 1.082 | 1.57 | 1.213 | 1.87 |

Even a 0.5 ms chirp response, i.e. a direct pulse seven times wider than the renderer's 0.07 ms spike, drives
both models to or below prior level. No practical loudspeaker excitation can be used raw: **the capture pipeline
must deconvolve with the recorded source waveform** (or the models must be trained on an excitation-normalised
input -- a pair-wise direct-arrival deconvolution applied in training as well as at test, which cycle 6 showed
costs f 0.36 when applied at test only).

## Addendum: known-source deconvolution oracle (cycle 12)

`sweep3ms_truedeconv`: the 3 ms chirp response Wiener-deconvolved with the *same* chirp (what saving the excitation
waveform at capture time allows). OAA 0.260 m (f 0.06), BatVision 0.268 m (f 0.01) -- the un-deconvolved
excitation defect is fully reversible when the source is known, and not reversible by self-deconvolution
(`selfdeconv`, `srcmatch`) or by training on self-deconvolved input (`../excnorm_ft_20261204/`).

## 2026-12-05: standardization target refit on all 12 training scenes (Codex audit item 7)

`cw_realdata/_trainstats_data_0422_r8.npz` (the `std` target of cycle 4) was accumulated from the first 21 loader
batches, i.e. 336 items of one scene. `trainstats_balanced.py` rebuilds the per-frequency mean/std from every 15th
training item (320 items, 12 scenes; corr with the original: mu 0.998, sd 0.994, mean |log ratio| 0.09 / 0.03).
`TRAINSTATS=<npz>` selects the file. Paper OAA on the yaw-stratified 120 subset (clean 0.2211, prior 0.7873):
std with the original target 0.3291 (f 0.19), with the balanced target 0.3139 (f 0.16);
`eq3dio_std` is identical to `std` in both cases (the per-frequency affine match removes a per-frequency gain by
construction). The balanced target lowers the cost a little (f 0.19 -> 0.16) but the cycle-4 reading stands:
per-frequency standardization to train statistics is not a remedy, it still costs f 0.16 on clean simulation.

## `<cond>_selfstd` (cycle 21, 2026-12-06): test-set self-standardisation as a training-free baseline

Result files (scrubbed `simgap_oracle.py` outputs, both checkpoints, all probes): `results/cycle21_selfstd/`.

`<cond>_selfstd` standardises the perturbed spectrograms to the manifest's OWN per-frequency mean/std (pre-pass over the
manifest, then the `std` affine match); `clean_selfstd` does the same on clean inputs. Motivation: an independent
device-transfer check with a linear echo reader found that per-device input standardisation alone matched the
capture-defect augmentation. On the stratified test slice it recovers nothing for either CNN -- OAA floor -30 dB
0.758 -> 0.755, floor -20 dB 1.082 -> 1.084, tail +12 dB 0.688 -> 0.725, sweep 0.5 ms 0.972 -> 1.001, eq3dio 0.325 -> 0.428,
and clean 0.221 -> 0.307; BatVision clean 0.251 -> 0.317, floor -30 1.010 -> 1.010, sweep 0.5 ms 0.740 -> 0.795. The models
use the absolute spectrogram level and spectral shape, which the affine match removes, so this baseline does not
substitute for the augmentation on the simulated defect axes; for real-device claims it still has to be reported.
