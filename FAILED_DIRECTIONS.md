# FAILED_DIRECTIONS — HEAR360 geometry prior (updated 2026-12-08)

Do not retry these without a new reason. Sources are in `HYPOTHESIS_TREE.md`,
`VERIFIED_KNOWLEDGE.md` and `experiments/geoprior_20261208/RUNS.md`.

| direction | what happened | why not again |
|---|---|---|
| Echo ENERGY profile read as the depth histogram | clean simulated echo: W1 to the true histogram 0.82 m, worse than the dataset-mean histogram (0.38 m); a -20 dB floor alone gives 3.23 m | energy per range depends on reflectance, falloff and the noise floor, not on pixel count. Use arrival time (onset vs nearest surface, Spearman 0.976) |
| Model-free heading profile (energy or onset) used directly as sector range support | val 1.10-1.13 m vs oracle 0.71-0.73 m at the same layout, mean scalar 0.846 m | no gain over the mean echo profile (1.13-1.14 m); the profile needs a learned reader, and the 90 deg layout needs a prior even with GT |
| Freezing a randomly initialised decoder (as a regulariser at low pair budgets) | pooled val 1.41 m at epoch 129 vs scratch 0.47 m; stopped by the futility rule | the encoder cannot make a random fixed decoder produce depth at this budget; only pretrained decoders are worth freezing |
| Plain depth autoencoder called a "geometry prior" | ae_val 0.049 m; latent masking 0.75 still 0.052 m | the latent holds as many numbers as the map, so it is near identity. Its decoder weights still help (see BEST_MODEL.json), but the name "prior" is not earned by this stage 1 |
| Reading a low-pair comparison at equal epochs | 10% pairs at 40 epochs = 10x fewer steps; scratch was simply under-trained | match samples seen (epochs x 1/fraction); judge only after the scratch curve flattens |
| Reading the gain at epoch ~100 of 400 | gap scratch vs frozen 34% at epoch 99, 11% at epoch 229 and still closing | early gap is mostly speed. Report speed and converged accuracy as two separate quantities |
| Non-deterministic low-pair runs | run-to-run spread 9.26% exceeds a 5% effect | always `--deterministic --seed-python-rng` |
| AFM / backbone swaps | closed by HQ | no further repeats |

Not failures: shuffled-echo control (A4) staying at the mean-depth-map level (0.73 vs 0.751 m) is
the expected result and shows the frozen-decoder gain needs true echo pairing.
