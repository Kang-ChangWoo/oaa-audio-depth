# Reverberation of the real rooms vs the training rooms (cycle 13, 2026-12-04)

Why does the real tail sit at -20 to -27 dB re direct and barely decay inside the 58 ms window? `rt60_compare.py`
measures Schroeder decay over 0-500 ms on the 1 s clips (2026-11-04 capture, 96 ear clips, two rooms) and on 60
Replica training IRs.

| | Replica train (60 IRs) | real "stroom" (48) | real "uroom" (48) |
|---|---|---|---|
| RT60 (s), median [p10, p90] | 0.55 [0.14, 0.66] | 2.12 [1.75, 2.54] | 1.60 [1.13, 2.35] |
| decay fit R^2 | 0.99 | 0.89 | 0.86 |
| level at 10 ms, dB re direct | -26 | -24 | -16 |
| level at 60 ms | -39 | -28 | -24 |
| level at 150 ms | -48 | -33 | -29 |
| level at 300 ms | -65 | -37 | -26 |
| level at 450 ms | -53 | -38 | -30 |

- The real rooms are **3-4 times more reverberant** than anything in the training distribution (RT60 1.6-2.1 s
  vs 0.14-0.66 s), and the reverberant level is 10-15 dB higher relative to the direct sound from 10 ms on.
- In the small room the late energy decays exponentially (R^2 0.89, -28 -> -38 dB from 60 to 450 ms): the "floor"
  inside the training window is mostly **room reverberation**, not electronics. The U-shaped room additionally
  shows a stationary component around -26 to -30 dB (levels stop falling after 150 ms), i.e. reverberation plus a
  noise floor. The clips have no pre-roll, so the electronic floor cannot be read off these files directly.

Reading (pre-registered): RT60 >= 2x the simulation and an exponential decay -> the dominant cause of the late
level is a **simulation-realism gap** (the rendered Replica rooms are far less reverberant than the recorded
rooms), with a capture noise floor on top in one room. The cycle-8 `floor` injections therefore also stand for
"rooms outside the training reverberation range", and the remedies split: (a) record in rooms whose RT60 is
inside the training range (furnished rooms, RT60 < 0.7 s) or (b) train with renders that cover long
reverberation (absorption randomisation); the sweep excitation (cycle 11) remains a pure capture defect.
