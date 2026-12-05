# Capture acceptance checks (what the next real recording must satisfy)

Outcome of the 2026-12-03 research cycles on the real-recording line (`../realdata_rotoracle_20261203`,
`../simgap_oracle_20261203`, `../binaural_contract_20261203`, `../physics_baseline_20261203`,
`../deconv_oracle_20261203`): the current captures cannot support any verdict about the models, because no
test-time operation makes their reflections resolvable as scene-specific, rotation-consistent structure. Before
a learned model is run on a new capture, the capture itself has to pass the checks in `capture_check.py`:

| check | target (met by the simulated training IRs) | 2026-11-04 capture |
|---|---|---|
| A direct-pulse width (20 % of peak) | <= 0.10 ms | 0.17 ms |
| B envelope 0.3-0.6 m round trip, dB re direct | <= -25 | -14.9 |
| C first envelope peak | >= 0.40 m (no rig reflection) | 0.12 m |
| D tail decay, 1-2 m band minus 8-10 m band | >= 8 dB | 3.0 dB |
| D3 envelope at 9.5-10.5 m round trip (about 60 ms), dB re direct (room inside the training reverberation range) | <= -26.2 (training median -31.7 on this checker's estimator + 5.5 dB, the OAA f 0.3 point of the cycle-15 tolerance curve) | -24.6 |
| D2 late envelope at 8-10 m round trip, dB re direct (room decay plus any floor) | <= -24.3 (training p90 on this checker's estimator; median -31.2) | -23.9 |
| E rotated re-capture: same-position minus cross-position similarity of directional energy | >= 0.3 | 0.00 |
| F measured geometry present (`geometry.json`) for scoring the *learned model's* horizon | present | absent |

Cycle 8 (`../simgap_oracle_20261203/`, addendum) showed that either defect alone -- the un-deconvolved 3 ms sweep
or a non-decaying floor at -25 dB -- drives both models below the train-mean prior in simulation, so A/B and D/D2 are
not cosmetic: they are each sufficient to break the models.

Cycle 13 (`../reverb_gap_20261204/`) found that the late level is mostly room reverberation (the real rooms' decay
is too slow to fit inside the 1 s clips, whereas the training renders fit at RT60 0.14-0.66 s; the 60 ms level is
10-15 dB above the training median), so D/D2/D3 flag *out-of-distribution rooms* as much as capture noise: until the
models are trained with long-reverberation renders, record in rooms with RT60 below about 0.7 s (furnished rooms).

Threshold calibration (2026-12-05 audit fix): D2 and D3 are calibrated on 60 Replica training IRs with the checker's
own band estimator (0.3 ms envelope, dB re the smoothed direct peak), which reads about 8 dB higher than the 1 ms
envelope re the raw peak used in `../reverb_gap_20261204/rt60_compare.py` (training median -31.7 vs -39.3 dB at
60 ms). The earlier targets (-33 / -40 dB) mixed the two scales; D2 is now a distributional gate (training p90) and
D3 keeps the +5.5 dB model-tolerance margin of cycle 15. On the recalibrated gates the 2026-11-04 capture still
fails every check A-E, and the simulated pseudo-capture passes A-D (D2 -29.7, D3 -30.4 dB).

Protocol changes implied by the failures: save the excitation waveform and deconvolve -- cycle 11 showed that even
a 0.5 ms raw chirp response costs the models f 0.9-1.3, so no impulsive source short enough exists in practice; A/B
have to be met by deconvolution; move the loudspeaker and mount so that no reflector sits within 0.5 m of the ears (C);
record the rotated set in the same session with the loudspeaker fixed to the rig (E); bring the late envelope at
8-10 m inside the training spread (D2: a less reverberant room, stronger or longer excitation with synchronous averaging, deconvolution); tape- or LiDAR-measure at
least one room and store `{scene: {azimuth_deg: wall_distance_m}}` as `geometry.json` (F). Cycle 10 (`../physics_baseline_20261203/sim_calibration.py`) showed that no training-free per-direction feature
reads wall distance even in simulation (r <= 0.35), so F is not a physics gate: once A-E pass, the learned
model's horizon is scored directly against the measured room, alongside the rotation and retest oracles.

A pseudo-capture assembled from simulated IRs passes A-D (see the run log in the results directory), which is
what makes the targets meaningful.

All three captures so far (2026-11-01 v2, 2026-11-03 v3, 2026-11-04 v4) fail A-D in the same way (direct width
0.12-0.20 ms, near band -14.8 to -14.9 dB, first peak 0.12-0.13 m, decay 3-6 dB); check E needs at least two
positions per room, which only the v4 capture has (specificity 0.00). The pseudo-capture from simulated IRs
passes A-D (0.07 ms, -34 dB, 0.96 m, 13 dB).

Model dependence of D3 (2026-12-05, cycle 16-D): the -26.2 dB line is the paper checkpoint's tolerance. The fine-tune with
reverberation-gain randomisation (`../augcapture_ft_20261204/`, `AUG_TAIL_DB=0,12`, 3 seeds) keeps f 0.19 at +12 dB
tail gain, i.e. its line is near -20 dB; `capture_check.py --d3-max -20` scores a capture against that model. Of the
seven recorded rooms, the four with a 60 ms level of -28 to -29 dB (hall, sroom, stroom; croom at -25/-26) fall inside
that range while the sweep (A/B) and floor (D2) failures remain.
