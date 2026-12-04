# Measurement-contract oracle: deconvolution by the direct arrival (cycle 6, 2026-12-03)

The training input is an impulse response (band-limited spike at sample 49, then reflections; the renderer's
direct pulse is low-pass: -13 dB at 5 kHz, -21 dB at 10-18 kHz, `sim_ref_direct_mag_48k.npz`). The real clips are
the raw response to a ~3 ms sweep, never deconvolved, with source / loudspeaker / microphone colouration included.
The source waveform is not available on this node, so each binaural pair is Wiener-deconvolved by its own direct
arrival (`deconv.py`, `deconv_pair`), optionally re-shaped to the simulated direct-pulse magnitude (`--srcmatch`).

## Two lessons about the operation itself (sim identity controls, BatVision, n = 120)

| operation on simulated IRs | MAE | f |
|---|---|---|
| clean | 0.264 | 0 |
| per-ear self-deconvolution (first version) | 0.83-0.89 | 1.1-1.2 |
| pair-wise, shared source estimate (L+R direct), common scale | 0.325 | 0.12 |
| pair-wise + source-spectrum match | 0.324 | 0.12 |
| pair-wise, OAA-CNN (clean 0.226) | 0.422 | 0.36 |
| pair-wise + source match, OAA-CNN | 0.461 | 0.43 |

Deconvolving each ear by its own direct equalises the two ears' arrivals and destroys the interaural cue; on
simulation that alone drives BatVision to prior level. The shared-source pair-wise form is close to an identity
for BatVision (f 0.12) but **not for OAA (f 0.36-0.43)**: the Wiener filter changes the fine spectral structure
of the pair enough to cost OAA a third of its simulation performance. Every real-data model number below has to
be read against that: for OAA the operation itself is a confound, so step (3) is interpretable only for BatVision;
the physics-baseline step (2) does not involve a model and stands on its own.

## Real captures (2026-11-04, 6 scene pairs)

Envelope statistics (median over 144 clips): direct width 0.17 -> 0.12 ms (sim 0.07); 0.3-0.6 m band -14.9 ->
-19.5 dB (sim -31); tail bands unchanged. The smeared direct is partly removed; the near band stays 11 dB above
simulation.

Scene specificity of simple directional features (retest r minus cross-position r, 4-direction vectors):
original clips <= 0.32 (and the one 0.32 is threshold-fragile); pair-wise deconvolved <= 0.20; source-matched
<= 0.18; wrong-source negative control 0.02-0.21. No feature separates "same position re-recorded" from
"different position" beyond the control.

Model oracles with deconvolved input (horizon profiles, 6 pairs):

| model | retest r0 base -> deconv | E base -> deconv |
|---|---|---|
| OAA Replica | 0.32 -> 0.40 | -0.30 -> -0.16 |
| OAA MP3D | 0.40 -> 0.18 | -0.03 -> -0.30 |
| BatVision Replica | 0.86 -> 0.74 | -0.28 -> -0.85 |
| OAA Replica, source-matched | 0.32 -> 0.38 | -0.30 -> -0.14 |
| OAA MP3D, source-matched | 0.40 -> -0.16 | -0.03 -> -0.33 |
| BatVision Replica, source-matched | 0.86 -> 0.74 | -0.28 -> -0.87 |

Pre-registered reading: step (1) only partially met (width yes, near band no), step (2) failed, step (3) failed
(OAA Replica moves in the right direction but by less than the +0.2 criterion; the others get worse). The
self-deconvolution cannot recover the contract: the reflections in these captures are not resolvable as
scene-specific structure by any test-time operation tried here, with or without the models.

## 2026-12-05 fix: template alignment (Codex audit item 3)

The direct-arrival template used to start 4 samples before the *peak* of the direct arrival, which for a 3 ms
tapered sweep lies well inside the sweep: roughly half of the excitation energy was left out of the template and
the deconvolved spike landed about 50 samples late (peak 102 instead of 49 on a synthetic 3 ms chirp). The template
now starts 0.1 ms before the half-height crossing of the smoothed envelope, and the output is re-aligned to the
first detectable onset. `python3 deconv.py --selfcheck` verifies: supplied and estimated impulse -> peak 49; 3 ms
chirps (Hann^0.5 and Hann^1 taper) -> peak 50-51, template energy 98 %. The cycle-6 and cycle-12 numbers quoted
above were produced with the old template; the pair-wise `selfdeconv` and `sweep3ms_selfdeconv` conditions of
`../simgap_oracle_20261203/` are the re-measurement.
