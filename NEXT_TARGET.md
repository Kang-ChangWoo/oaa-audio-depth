# NEXT_TARGET — one bottleneck (updated 2026-12-08)

**Does the frozen pretrained decoder's gain survive convergence, and does it grow as pairs get scarcer?**

Known (10% pairs, validation, one seed, runs at epoch ~230 of 400): the frozen decoder reaches
every accuracy level in 58-75% of the scratch epochs and has flattened at 0.314 m; scratch is at
0.352 m and still falling about 0.005 m per 10 epochs. Fine-tuning the same decoder fits the
training pairs better and validates worse (0.336 m).

What decides it:
1. Phase A to epoch 400, then paired per-image CI on test (scratch vs frozen).
2. Phase E (`hq_launch/phaseE.sh`): scratch vs frozen at 5% and 1% pairs, same samples seen.
   Reading: converged relative gap grows 10% -> 5% -> 1% = data-efficiency gain;
   gap near zero at all three = speed-only gain (still reported, as steps-to-accuracy).

Not the target now: method D (range-support interface), new stage-1 designs.
3. Control a5 (`hq_launch/phaseA.sh <card> a5 0`): decoder frozen at random init. Decides whether the gain
   comes from the pretrained weights or from not training the decoder at all.
