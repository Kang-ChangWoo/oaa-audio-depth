# Training-free physics baseline on the real captures (cycle 5, 2026-12-03)

Question: do the recordings themselves carry rotation-consistent geometry that a model could read, or is the
failure of the learned models (`../realdata_rotoracle_20261203/`) already a property of the data? Following the
research guide, the strongest *simple* baseline (first-reflection time per ear direction) and a directional energy
feature are pushed through the same test-retest / scene-specificity checks, with no training.

- `first_echo_baseline.py`: per ear clip, align the direct arrival, smoothed Hilbert envelope, first prominent
  peak after the direct window; d = c t / 2. Directions = ear azimuths (heading +- 90). Also tail/direct energy.
- Data: 2026-11-04 3Dio capture, 6 scenes, base rings 0/90/180/270 and 45/135/225/315, rotated capture ring.

## Findings

1. **The first reflection in every clip is the rig itself**: 0.21-0.27 m in all 6 scenes and all directions,
   threshold-independent (-12/-18/-24 dB). A wall-first-echo feature has to start its search later.
2. **Directional tail/direct energy is perfectly repeatable and perfectly scene-independent**: correlation of the
   4-direction vectors between a scene and its own rotated re-capture is 0.98 (which also fixes the mount rotation
   sign: rotated heading 0 = physical 45), but it is also 0.98 between *different positions* and *different rooms*.
   It is a rig/ear signature, not geometry.
3. **Later first-echo features carry no scene-consistent information** either: retest r 0.04-0.85 with
   cross-position / cross-room r of the same size or larger (e.g. >= 4 ms, -12 dB: retest 0.85, cross-room 0.80).
4. **Dynamic range** (`fig_dynamic_range.png`, median envelope in dB re direct): the real "direct" decays over
   0.6 m of round trip (-15 dB at 0.3-0.6 m vs -31 dB in simulation) because the excitation is a 3 ms sweep whose
   response was never deconvolved; from 1 m on the real tail sits at -20 to -24 dB and barely decays, while the
   simulated IR decays to -31 dB by 8-10 m. Echo prominence within 1-6 m is similar (real 11.5 dB, sim 13.8 dB), so
   reflections are present but smeared by the ~3 ms source and overlapped.

Pre-registered reading: the "recordings carry geometry" branch (baseline retest >= 0.6 *and* scene-specific) is
not met; the repeatable directional structure is rig signature. This moves the suspected bottleneck from the
models to the **measurement contract**: the training input is an impulse response with a band-limited spike,
the real input is the raw response to a 3 ms sweep (no deconvolution, source and microphone colouration
included). The next oracle (cycle 6) deconvolves each clip by its own direct arrival and re-runs these checks and
the model oracles.

## Addendum: the same baselines against ground truth in simulation (cycle 10, `sim_calibration.py`)

Per ear direction, Replica test (n = 120 x 8), azimuth convention fitted on train and evaluated on test, shuffled
null |r| 0.05-0.08: first-reflection distance r 0.17-0.21 (MAE 1.9-2.1 m; predicted 0.3-1.4 m, i.e. floor,
ceiling and nearby objects, not the wall in that direction); log tail/direct -0.14; energy centroid -0.17;
1-3 m vs 3-6 m band ratio 0.24; 50 %-energy distance 0.35. **No simple directional feature reads the wall
distance in simulation either.** The learned model reaches 0.23 m MAE on the same data, so geometry in binaural
echo sets is a multi-observation inference, not a per-direction peak-picking problem.

Consequences: (1) the real-data failure of these baselines (above) was expected and says nothing about the
captures by itself -- only the *scene-specificity* comparison (same position vs other position) is a data
check; (2) acceptance check F cannot be "physics baseline vs measured geometry" (threshold r 0.7 is unreachable
even in simulation); it becomes "the learned model's horizon vs measured geometry once A-E pass", i.e. the model
is the instrument and the measured room is its first real test.
