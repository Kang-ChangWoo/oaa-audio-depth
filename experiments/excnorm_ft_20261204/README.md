# Excitation-normalised input, fine-tune A vs control B (cycle 12, 2026-12-04)

Hypothesis: applying the pair-wise direct-arrival deconvolution (`excnorm.py`, `EXC_NORM=1`) in training *and*
evaluation frees the model from the renderer's pulse shape (cycle 11: even a 0.5 ms raw chirp response costs
OAA f 1.3). Both runs start from `comparison/oaa_r8_fin/best.pth`, 8 epochs, lr 1e-4, warm-up 1, otherwise the
paper r8 recipe (`COMMAND.txt`); A has `EXC_NORM=1`, B is the matched control. One 3090 each, about 1.5 h.

Validation (clean input, per epoch): A 0.407 -> 0.306 m (still falling at epoch 8), B 0.266 m flat.

Test subset (n = 120), evaluated with the same `EXC_NORM` setting as trained; conditions injected on the waveform
*before* the normalisation (sweep*, floor) or on the magnitude *after* it (eq*, earmean):

| condition | A (EXC_NORM=1) | B (control) | paper ckpt (cycle 2/8/11) |
|---|---|---|---|
| clean | 0.259 | 0.225 | 0.226 |
| sweep 0.5 ms (raw chirp response) | 0.841 | 0.935 | 0.934 |
| sweep 3 ms | 1.083 | 1.082 | 1.082 |
| floor -20 dB | 1.048 | 1.029 | 1.027 |
| eq3dio (magnitude-domain, after normalisation) | 0.340 | 0.327 | 0.326 |
| eqrand6 (magnitude-domain) | 0.294 | 0.266 | 0.266 |
| ear-mean | 0.536 | 0.462 | 0.462 |

Pre-registered verdict: **Kill**. The normalised model is not invariant to the excitation (sweep 3 ms f 1.6, sweep
0.5 ms f 1.1), costs 0.034 m clean, and is slightly worse everywhere else. Self-deconvolution by a 3.5 ms direct
window cannot undo a 3 ms excitation (the window then contains the smeared direct plus the first reflections),
and training on it does not change that. The eq rows do not test the normalisation (they are applied after it).

The decisive comparison is the known-source oracle in `../simgap_oracle_20261203/` (`sweep3ms_truedeconv`):
deconvolving the 3 ms response with the *recorded* source waveform restores BatVision to 0.268 m (f 0.01) --
see the cycle-12 report for OAA -- so saving the excitation waveform at capture time is both necessary and
sufficient on this axis; no model-side normalisation substitutes for it.
