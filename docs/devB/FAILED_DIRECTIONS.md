# FAILED_DIRECTIONS — Developer B session (updated 2026-12-08T10:46Z)

Each entry: what, the fair-experiment evidence, why it failed (implementation / method / hypothesis), what was learned.

| direction | evidence | class | lesson |
|---|---|---|---|
| clean-anchored training at the costly operating point (16 ep P 0.9) | cycle 22: val cost +0.0107 -> +0.0079 only, sweep 3 ms f 0.58 -> 0.69 (`results/cycle22_anchored16/`) | method | anchoring removes dilution-type cost (BatVision 8 ep), not exposure-type cost |
| clean-anchoring on OAA at 8 ep | cycle 19: plain CDR cost on OAA is +0.0006 val / +0.0017 held-out, nothing to remove | measurement | judge costs on val / held-out, never on the 120 test slice alone |
| test-time self-standardisation as a substitute for CDR | cycle 21: recovers no defect axis, clean +0.07-0.09 (both CNNs) | method | normalisation baselines belong to the real-device line (l2re) |
| CDR generality to MP3D at 4 ep fine-tune | cycle 20: floor axes transfer, 0.5 ms sweep worse, clean +7 % | hypothesis (scope) | state as scope limit; not pursued (role change) |
| E2 tail + sweep augmentation as one deployment recipe | cycle 17 E2: tail f 0.05, sweep 3 ms f 0.22, but floor -20 f 0.84 (bar 0.75) | method (interference) | the two augmentations trade one axis; report both operating points |
| 40-ep CDR "clean cost" vs the single paper checkpoint | cost +0.015-0.026 was a seed-selection artefact; vs matched controls -0.002 | measurement | never compare against one selected seed at 100 % |
| instance-norm input baseline (cycle 23) | withdrawn before running (HQ v4 role split) | scope | normalisation is l2re / Echo Hearing's topic |
| J1: label-free range-energy profiles as A's range support (joint test) | val 1.084 m vs mean map 0.751; sector = direction-free | hypothesis (evidence content) | raw energy profiles carry no decodable range evidence without a prior; B's value must come from cross-heading prediction (T1) |
| B1 at 3 % pairs with encoder lr x 0.1 | PIVOT at 25 %: val 0.779 vs scratch 0.519 (epoch 300 of 1200) | method (optimisation) | at 144 pairs the pinned encoder does not adapt; V2a (lr x 1.0) tests the signature |
| B2: SSL encoder frozen for the first half of stage 2 | seed 0 -30.6 % vs scratch (0.470 vs 0.360); seed 1 -3.6 % [-5.7, -1.6] (0.373 vs 0.360) and -15.6 % vs B1 at the same seed -> closed on 2 seeds | method | the encoder must adapt from step 0 when the decoder is scratch |
| B0: plain multichannel MAE (T2 only) as the acoustic prior | -1.3 % [-2.6, +0.1] vs scratch; B1 - B0 = +0.0185 [+0.0119,+0.0251] rel 5.1% | method (objective) | masked modelling alone carries no geometry; the cross-heading / arrival tasks do |
| B1 encoder at 3 % pairs (144), encoder lr x1.0 (V2a), 1200 ep | -19.3 % [-21.2, -17.4] vs scratch (0.5468 vs 0.4583), uniform over scenes and depth quartiles; equal train loss | method (budget regime) | the SSL encoder as built is not a few-pairs prior: with 144 pairs it generalises worse at every lr, with no early lead; the gain exists only from 10 % up (30 % pending) |
| encoder lr multiplier 0.1 on the SSL-initialised encoder (A's interface default) | at 10 %: 0.3459 vs 0.2923 with x1.0 (same encoder, same seed; -15.5 % [-16.9, -14.2]); the scene dependence (apartment_2 hurt) disappears at x1.0 | method (optimisation) | the pretrained encoder must adapt at full lr; a pinned encoder also explains B2 and the A x B failure (verdict 6, run with x0.1) |
| SSL encoder init as a FULL-pair competitiveness gain (100 %, r8 recipe, enc lr x1.0, any pool) | vs seed-matched deterministic scratch 0.2376: pooled -3.6 % [-4.5, -2.8], Replica-only -4.1 %, MP3D-only -3.1 %, all scenes negative (seed 0; seed 1 pending) | hypothesis (competitiveness) | the earlier gains were comparator artefacts (non-deterministic scratch seeds, warmup mismatch); the deterministic same-recipe scratch equals the published checkpoint; the prior does not add accuracy at full pairs |
