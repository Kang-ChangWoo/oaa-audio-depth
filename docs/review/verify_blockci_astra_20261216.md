Verified detached HEAD `3a509a6`, which matches `origin/main`.

1. **CONFIRMED — Registration.** Commit `4d00fab` added only the README. It specified 5,000 percentile resamples and the rule for comparing intervals with zero and each yardstick. Its direct child `77f2931` committed the first block-bootstrap results.

2. **CONFIRMED — Receiver positions.** Running the loaders’ index functions against the data gave 1,200 images at 300 positions each for Replica off3 test and validation, and 3,600 images at 900 positions for MP3D test. Every consecutive quartet contained yaw slots 0–3 at one scene and position. No quartet crossed a scene boundary.

3. **CONFIRMED — Independent recomputation.** I paired the committed per-image MAEs by index and resampled scratch minus STFT 5,000 times. Seed 0 reproduced the reported 95% intervals in metres.

   | Contrast | Mean | Image interval | Position interval |
   |---|---:|---|---|
   | Warm-up 8, seed 0 | +0.01316 | [+0.01081, +0.01567] | [+0.00882, +0.01838] |
   | Warm-up 4, seed 1 | −0.00394 | [−0.00694, −0.00075] | [−0.00979, +0.00212] |

   Bootstrap seed 1 gave the same two decisions.

4. **CONFIRMED — Draft wording.** At warm-up 8 the fixed-pair gain stays positive, but its block interval includes the 0.0089 m null yardstick. At warm-up 4 the seed-1 point estimate stays negative, but its direction is unresolved. The protocol’s 24/26 count combines 16/18 unchanged in `block_ci.json` with 8/8 unchanged in the MP3D row-11 addendum. Those eight used off-repository scores, beyond the README’s committed-input scope.
