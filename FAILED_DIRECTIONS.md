# FAILED_DIRECTIONS — HEAR360 geometry prior (updated 2026-12-08)

Do not retry these without a new reason. Sources are in `HYPOTHESIS_TREE.md`,
`VERIFIED_KNOWLEDGE.md` and `experiments/geoprior_20261208/RUNS.md`.

| direction | what happened | why not again |
|---|---|---|
| [DO NOT CITE until unit correction (2026-12-11): computed by a script that treats the stored cubemap z-depth as range] Echo ENERGY profile read as the depth histogram | clean simulated echo: W1 to the true histogram 0.82 m, worse than the dataset-mean histogram (0.38 m); a -20 dB floor alone gives 3.23 m | energy per range depends on reflectance, falloff and the noise floor, not on pixel count. Use arrival time (onset vs nearest surface, Spearman 0.976) |
| [DO NOT CITE until unit correction (2026-12-11): computed by a script that treats the stored cubemap z-depth as range] Model-free heading profile (energy or onset) used directly as sector range support | val 1.10-1.13 m vs oracle 0.71-0.73 m at the same layout, mean scalar 0.846 m | no gain over the mean echo profile (1.13-1.14 m); the profile needs a learned reader, and the 90 deg layout needs a prior even with GT |
| Freezing a randomly initialised decoder (as a regulariser at low pair budgets) | pooled val 1.41 m at epoch 129 vs scratch 0.47 m; stopped by the futility rule | the encoder cannot make a random fixed decoder produce depth at this budget; only pretrained decoders are worth freezing |
| Plain depth autoencoder called a "geometry prior" | ae_val 0.049 m; latent masking 0.75 still 0.052 m | the latent holds as many numbers as the map, so it is near identity. Its decoder weights still help (see BEST_MODEL.json), but the name "prior" is not earned by this stage 1 |
| Reading a low-pair comparison at equal epochs | 10% pairs at 40 epochs = 10x fewer steps; scratch was simply under-trained | match samples seen (epochs x 1/fraction); judge only after the scratch curve flattens |
| Reading the gain at epoch ~100 of 400 | gap scratch vs frozen 34% at epoch 99, 11% at epoch 229 and still closing | early gap is mostly speed. Report speed and converged accuracy as two separate quantities |
| Non-deterministic low-pair runs | run-to-run spread 9.26% exceeds a 5% effect | always `--deterministic --seed-python-rng` |
| Low-pair (1 / 5 / 10%) frozen-decoder line as a paper contribution | +4.0% at 10% (seed 0), frozen seed term 2.7%; at 1% the frozen arm sits at the mean-map level (val 0.74-0.79 m to epoch 699); stage 1 is near an identity autoencoder | stopped by direction reset 2026-12-09: generic decoder pretraining, equal-step low-pair runs save no compute. Do not call it a geometry prior |
| Fixing range content (global range profile, per-image scale) on the full-pair model | GT range distribution with the model's own rank order: 0.2698 -> 0.2677 m (val); GT per-image scale: 0.2773 (worse) | the error is where the ranges are placed, not which ranges; do not build a range-profile / scale corrector |
| Fine-arrangement prior (inside 11-deg cells) on the full-pair model | only 0.011 m of 0.270 m lies inside 16-px cells, for every checkpoint read | a decoder / texture prior has at most 4% headroom there |
| SSL encoder init (lr x0.1) + frozen depth-pretrained decoder, 10% pairs | test 0.3505 vs scratch 0.3149 and frozen-only 0.3024; worse in all three test scenes | the two priors do not add in this harness; one seed, one lr setting, not pursued |
| Inter-channel phase as two extra stem planes (`--pair-feat ipd`), full pairs | test 0.2960 vs ctrl 0.2504 (-18%), all scenes worse; train loss also worse (0.0153 vs 0.0087); constant planes start the same way | the constant-plane control is fine (0.2415), so the raw per-bin phase planes themselves hurt; zero-init arms not run. Not shown: that a cleaner phase/time-difference feature has no cue |
| Relative-pose inter-observation attention (channel-to-channel only), full pairs | test 0.2465 vs ctrl 0.2504, +0.0039 m, below the 0.010 m bar and below a no-information control (+0.0089) | undecided = no supported gain; pose encoding between channels is not the lever |
| Reading an image-level paired CI > 0 as a gain | a no-information control gets +0.0089 m, CI [0.0069, 0.0110] | require the CI lower end above 0.010 m and all scenes agreeing |
| Input cues at full pairs: short-window STFT plane, weighted phase (Phase F) | short window: seed 0 +0.0073 m, seed 1 -0.0039 m vs matched scratch; weighted phase +0.0009; seed spread 0.018-0.030 m | no effect beyond seed spread; the placement part did not move; closed |
| Choosing the second heading from the first heading's echo (Phase G) | oracle choice beats best fixed by 0.011 / 0.015 m, but a linear selector on the first echo gets +0.0010 / +0.0001 m (seed 1 n.s., one scene worse) | the first echo does not carry what picks the second; closed in this budget (no RL) |
| AFM / backbone swaps | closed by HQ | no further repeats |

Not failures: shuffled-echo control (A4) staying at the mean-depth-map level (0.73 vs 0.751 m) is
the expected result and shows the frozen-decoder gain needs true echo pairing.
