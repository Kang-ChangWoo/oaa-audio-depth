# Sim-to-real gap oracle at test time (2026-12-03)

Bound how much each *measured* real-recording deviation can cost the paper checkpoints, by injecting it into
simulated test IRs (no training). Companion to `../realdata_rotoracle_20261203/` (which showed that zero-shot
real-data panoramas do not follow the rig).

- `simgap_oracle.py`: one (checkpoint, condition) per call, CPU-capable; `aggregate.py`: table + figure.
- Subset: Replica off3 test, every 10th sample (n = 120). Sanity: clean subset MAE 0.2259 (OAA) / 0.2641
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
