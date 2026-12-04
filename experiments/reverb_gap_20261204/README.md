# Reverberation of the real rooms vs the training rooms (cycle 13, 2026-12-04)

Why does the real tail sit at -20 to -27 dB re direct and barely decay inside the 58 ms window? `rt60_compare.py`
measures Schroeder decay over 0-500 ms on the 1 s clips (2026-11-04 capture, 96 ear clips, two rooms) and on 60
Replica training IRs.

| | Replica train (60 IRs) | real "stroom" (48) | real "uroom" (48) |
|---|---|---|---|
| RT60 (s), median [p10, p90], noise-aware fit (2026-12-05) | 0.55 [0.14, 0.66] (58/60 valid) | no valid fit (0/48) | no valid fit (0/48) |
| RT60 (s), original fit without noise correction (withdrawn) | 0.55 | 2.12 | 1.60 |
| last-50 ms level, dB re direct (noise estimate) | < -110 | -37 | -32 |
| level at 10 ms, dB re direct | -26 | -24 | -16 |
| level at 60 ms | -39 | -28 | -24 |
| level at 150 ms | -48 | -33 | -29 |
| level at 300 ms | -65 | -37 | -26 |
| level at 450 ms | -53 | -38 | -30 |

- The real rooms are far more reverberant than anything in the training distribution: the reverberant level is
  10-15 dB higher relative to the direct sound from 10 ms on, and the decay does not come down far enough inside
  the 1 s clips to be fitted. The RT60 figures of 1.6-2.1 s first reported here came from a Schroeder fit without
  noise correction (the stationary-noise control returned a spurious 0.83 s); with the noise-aware fit
  (noise power from the last 50 ms, fit stopped 10 dB above the expected integrated noise, >= 10 dB span, R^2 >= 0.9)
  no clip of the 2026-11-04 capture yields a valid RT60, so only "slower than the training rooms" is supported.
- In the small room the late energy decays exponentially (R^2 0.89, -28 -> -38 dB from 60 to 450 ms): the "floor"
  inside the training window is mostly **room reverberation**, not electronics. The U-shaped room additionally
  shows a stationary component around -26 to -30 dB (levels stop falling after 150 ms), i.e. reverberation plus a
  noise floor. The clips have no pre-roll, so the electronic floor cannot be read off these files directly.

Reading (pre-registered, criterion "RT60 >= 2x the simulation and an exponential decay"; after the fit correction the
evidence is the 10-15 dB higher late level and the un-fittable decay rather than a measured RT60 ratio): the dominant cause of the late
level is a **simulation-realism gap** (the rendered Replica rooms are far less reverberant than the recorded
rooms), with a capture noise floor on top in one room. The cycle-8 `floor` injections therefore also stand for
"rooms outside the training reverberation range", and the remedies split: (a) record in rooms whose RT60 is
inside the training range (furnished rooms, RT60 < 0.7 s) or (b) train with renders that cover long
reverberation (absorption randomisation); the sweep excitation (cycle 11) remains a pure capture defect.

## All rooms recorded so far

| capture | room | RT60 (s), noise-aware fit (valid clips) | old fit (withdrawn) | level at 60 ms (dB re direct) |
|---|---|---|---|---|
| 2026-11-01 v2 | hall | no valid fit (0/16) | 2.08 | -29 |
| 2026-11-01 v2 | croom | 0.84 (1/16) | 0.94 | -26 |
| 2026-11-01 v2 | sroom | no valid fit (0/16) | 2.08 | -28 |
| 2026-11-03 v3 | croom | 0.78 [0.76, 0.81] (6/48) | 0.95 | -25 |
| 2026-11-03 v3 | bhall | 0.94 [0.90, 1.00] (4/16) | 1.04 | -21 |
| 2026-11-04 v4 | stroom | no valid fit (0/48) | 2.12 | -28 |
| 2026-11-04 v4 | uroom | no valid fit (0/48) | 1.60 | -24 |
| Replica training renders | p10 / median / p90 | 0.14 / 0.55 / 0.66 (58/60) | same | -48 / -39 / -28 |

Where the noise-aware fit succeeds at all (corner room, big hall) the RT60 is 0.8-1.0 s, above the training p90
of 0.66 s; in the other rooms the decay is too slow to be fitted inside the 1 s clips. Every room's 60 ms level is
10-18 dB above the training median. No capture to date has been inside the acoustic range the models were trained on.

## Inside the training range, more reverberation means *lower* error (cycle 14)

Per-image OAA error on the 120-sample test subset (clean input) against the acoustics of each sample's own IR
(Spearman; partial = rank correlation after controlling the GT mean depth):

| statistic | Spearman rho with MAE | partial |
|---|---|---|
| RT60 | -0.39 | -0.37 |
| level at 60 ms re direct | **-0.47** | **-0.51** |
| level at 10 ms | -0.19 | -0.16 |
| log tail/direct | -0.22 | -0.18 |
| GT mean depth | +0.13 | |

Tertiles by 60 ms level: -48 dB -> MAE 0.234, -42 dB -> 0.191, -38 dB -> 0.168. Within the distribution the
model *benefits* from reverberant energy (it is a cue, consistent with the September tail-ablation study). The
collapse on the real rooms (60 ms level -21 to -29 dB, RT60 >= 0.8 s where it can be fitted) is therefore an extrapolation failure
10-18 dB outside the training range, not a monotone penalty on reverberation -- which argues for training with
renders that extend the reverberation range (the model should be able to use it) and, until then, for recording
in rooms inside the range.

## Tolerance curve: how far above the training reverberation level the models survive (cycle 15)

Tail after the direct arrival raised by +N dB on clean simulated test IRs (decay shape kept, pair re-normalised):

| tail gain | +1.5 dB (tdr x1.4) | +3 | +6 | +9.5 (tdr x9) | +12 | +15 |
|---|---|---|---|---|---|---|
| OAA f | 0.04 | 0.11 | 0.33 | 0.63 | 0.81 | 0.94 |
| BatVision f | 0.04 | 0.16 | 0.51 | 0.91 | 0.98 | 1.05 |

OAA crosses f 0.3 at about +5.5 dB and reaches prior level at about +16 dB; BatVision at +4 and +12 dB. With the
training median 60 ms level at -39 dB re direct, the room acceptance line for the current models is a 60 ms level
of about **-33 dB** (check D3). The recorded rooms sit at -21 to -29 dB, i.e. 4-12 dB over the line, which by this
curve alone costs OAA f 0.3-0.8 before the sweep excitation and the noise floor are counted.
