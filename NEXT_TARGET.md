# NEXT_TARGET — one bottleneck (updated 2026-12-09)

**Is the 4% test gain of the depth-pretrained decoder larger than seed noise, and does it grow when pairs are scarcer?**

Known (10% pairs, per-image test, one seed): scratch 0.3149, frozen 0.3024, fine-tuned 0.3036 m.
Scratch vs frozen +0.0125 m, CI [0.0082, 0.0169], 4.0%: positive, under the pre-registered 5% bar.
Frozen and fine-tuned tie on test. The gain is largest on the hardest val scene (11%) and on
images where scratch errs most (corr 0.52). Speed: frozen reaches its best at epoch 219, scratch at 289.

Second question, raised by external review (HQ 2026-12-09): **is the gain geometric at all?** The
Phase A stage 1 is close to an identity depth autoencoder, so the frozen arm is generic
depth-decoder pretraining until a control says otherwise.
Scene-level reading of seed 0 (3 test scenes): frozen +4.9 / +3.6 / +3.4% (consistent), fine-tuned
+3.5 / +8.2 / -4.4% (not consistent).

Queue order from 2026-12-09 (HQ): Phase E 1% pair, scratch seed 1, tile-scrambled stage-1 control
(`geoA_a2scr`), Phase E 5% pair, input-masked stage 1 (`geoA_a2in75`). Items below keep their text.

What decides it:
1. Seed 1 of scratch and frozen (`hq_launch/phaseA.sh <card> a1 1`, `... a2 1`): does the sign and
   size hold? Developer B measured a 0.03-0.05 m seed term on the full-data recipe.
2. Phase E (`hq_launch/phaseE.sh`): scratch vs frozen at 5% and 1% pairs. Gap growing as pairs
   shrink = pair-efficiency gain worth maximising; flat = a small constant initialisation effect.
3. Control a5: DONE (stopped at epoch 129, futility). A decoder frozen at random init reaches only 1.41 m where
   scratch has 0.47 m: freezing alone does not help; the depth-pretrained content does.
4. Arm a2in75: stronger stage 1 (input-masked), tests whether prior quality is the lever.

Not the target now: method D (range-support interface).
