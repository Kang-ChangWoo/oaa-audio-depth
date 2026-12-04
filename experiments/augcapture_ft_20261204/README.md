# Capture-defect randomisation fine-tune A vs control B (cycle 9, 2026-12-04)

Can the model side absorb the two capture defects that break it (cycle 8: un-deconvolved sweep excitation and a
non-decaying noise floor)? `augcapture.py` (`AUG_CAPTURE=1`, P 0.7, floor rms U[-45, -22] dB re direct, chirp length
U[0, 3] ms with probability 0.5) was applied during an 8-epoch fine-tune of `comparison/oaa_r8_fin` (lr 1e-4,
warm-up 1, paper r8 recipe otherwise); B is the matched control without augmentation. One 3090 each, 1.5 h.

Note on validation: the data-module hook also augments the validation inputs while `AUG_CAPTURE=1` is set, so the
in-training val curve of A (0.616 -> 0.358 m) measures *augmented* inputs; the clean test numbers below are the
ones to read.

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
