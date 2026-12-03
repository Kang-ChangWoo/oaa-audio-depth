# Binaural-contract check on the real captures (2026-12-03)

Follow-up to `../simgap_oracle_20261203/`, where removing the interaural level cue was the largest single
realistic degradation in simulation (OAA f 0.43, BatVision 0.70). Two questions: do the real binaural captures
carry the interaural cues the models were trained on, and does removing those cues at inference make the real
predictions more repeatable or more scene-like?

- `interaural_stats.py`: cue statistics after the training alignment/normalisation, 72 real pairs (2026-11-04
  3Dio capture, base + rotated) vs 200 Replica training pairs.
- `earmean_effect.py` (+ `cw_realdata/infer_realdata_main.py --ear-mean`): test-retest and rotation-equivariance
  with and without the ear-mean ablation on 6 scene pairs.

## Cue statistics (median |value| unless noted)

| cue | real | sim | note |
|---|---|---|---|
| broadband ILD, dB | 1.45 | 1.96 | real 0.74 x sim |
| ILD 0.5-2 kHz, dB | 0.75 | 1.59 | real half of sim |
| ILD 2-8 kHz, dB | 2.04 | 2.27 | similar |
| ILD 8-16 kHz, dB | 3.51 | 2.18 | real larger (pinnae) |
| ITD of the direct arrival, samples @48 k | 3.5 (IQR 6.5) | **0 (all pairs)** | the renderer puts both ears' direct at the same sample; real ears differ by ~70 us |
| inter-ear log-magnitude correlation | 0.916 | 0.909 | same |
| tail/direct energy | 0.86 | 0.61 | as measured before |

The contract is violated only partially: the low band carries half the level difference, the high band more,
and the simulation has no interaural time difference at all while the real capture does. Since the models consume
magnitude spectrograms, the ITD difference is mostly invisible to them.

## Ear-mean at inference (6 pairs, horizon profiles)

| model | retest r0 (base@45-ring vs rotated capture) | E (correct 45-degree roll minus best wrong roll) |
|---|---|---|
| OAA Replica | 0.32 -> 0.29 | -0.30 -> -0.49 |
| OAA MP3D | 0.40 -> -0.08 | -0.03 -> -0.42 |
| BatVision Replica | 0.86 -> 0.96 | -0.28 -> -0.73 |

Removing the interaural level cue does not help: OAA becomes no more repeatable and less equivariant; BatVision
becomes *more* repeatable and *less* equivariant, i.e. an even purer function of the heading-slot assignment.
Pre-registered reading: the "ear-mean helps" branch (needed +0.2) is rejected; the direction of the change
(worse by 0.2-0.4 in E) says the models do use the real interaural cue in some consistent way, so the interaural
mismatch is not what breaks scene reading on real data.

## What this leaves

Across the three oracles: (1) zero-shot real panoramas do not follow the rig; (2) the measured amplitude
deviations are individually minor for OAA and do not add up to the failure (see combo2); (3) the interaural
mismatch is partial and removing the cue does not help; (4) in simulation the models' gain depends entirely on the
channel-to-pose assignment (a proper per-sample channel derangement sends them to prior level; cycle 7 corrected
the weaker fixed-permutation control used in cycle 2). So in simulation the models do read directional geometry;
on the real captures that directional structure is not present in a form any of the tested operations can
recover -- the later cycles (physics baseline, deconvolution) place the bottleneck in the capture itself.
