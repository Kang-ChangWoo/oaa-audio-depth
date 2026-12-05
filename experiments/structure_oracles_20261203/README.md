# GT-only structure oracles (cycle 7, 2026-12-03)

What does a depth map cost when only part of its structure is known? Replica off3 test, cos-latitude-weighted
per-image MAE (`gt_oracles.py`, no model involved):

| oracle | n = 120 subset | full test (1200) |
|---|---|---|
| train-mean map (prior) | 0.772 | 0.789 |
| + the image's true mean depth (room scale), original: plain masked GT mean vs unmasked prior mean | 0.774 | 0.773 |
| + room scale, cos-weighted valid means matched (`scalar_cw`, 2026-12-05 audit fix) | | 0.727 |
| + room scale through a train-fitted per-pixel affine prior (`scalar_lin`, 2026-12-05) | | 0.747 |
| true per-elevation profile (rows) | 0.647 | 0.639 |
| true per-azimuth profile (cols) | 0.607 | 0.615 |
| OAA-CNN, clean input (subset) | 0.226 | 0.237 (compare.json) |
| OAA-CNN, 8 channels permuted with ONE fixed permutation (`chanshuffle`) | 0.505 | |
| OAA-CNN, per-sample derangement of the 4 yaw pairs + random L/R swap (`chanshuffle2`) | 0.784 | |
| BatVision, `chanshuffle` / `chanshuffle2` | 0.604 / 0.792 | |

Reading (corrected 2026-12-05, Codex audit item 12): the original scalar oracle matched a masked plain mean to an
unmasked prior mean, which hid the gain; with the valid cos-weighted means matched, knowing the room scale buys
0.06 m (0.789 -> 0.727, 8 %), and a train-fitted scalar-conditioned prior 0.747. So "scalar = prior" is withdrawn:
room scale alone is worth about 8 %, still far from the models' 0.24, and even the true elevation or azimuth
profile leaves 0.61-0.65 m. The fixed-permutation control of cycle 2 (0.505) therefore retained real 2-D
structure -- the fixed permutation `[5, 4, 2, 6, 7, 3, 1, 0]` keeps no pair intact, but a *fixed* relabelling
still presents the same four binaural pairs, so the model can recover part of the layout up to a frame change.
With the proper per-sample derangement both models fall to prior level (OAA 0.784, BatVision 0.792, f ~ 1.0; note that
this is also above the 0.727 a room-scale-aware prior reaches, so the deranged models do not even retain room scale):
**nothing of the simulation gain is channel-agnostic**. This corrects point 4 of `../simgap_oracle_20261203/README.md`
(written from the weak fixed-permutation control): in simulation the models' entire gain rides on the
channel-to-pose assignment, i.e. on directional geometry, which is exactly what the real captures fail to carry.

## 2026-12-05: yaw-only and ear-only shuffle controls (Codex audit item 10)

`chanshuffle2` destroys the yaw assignment and the ear identity at once. Scored separately on the yaw-stratified
120 subset (`simgap_oracle.py --cond yawshuffle | earswap | chanshuffle2`; prior 0.787 on this manifest, room-scale
prior 0.727 on the full test):

| input | OAA-CNN | BatVision |
|---|---|---|
| clean | 0.221 | 0.251 |
| `yawshuffle`: 4 yaw pairs deranged, L/R kept | 0.917 | 0.933 |
| `earswap`: L and R swapped in every pair, yaws kept (= mirrored scene) | 0.992 | 1.016 |
| `chanshuffle2`: both | 0.734 | 0.782 |

Both single-cue controls land *above* the prior (0.79) by 0.13-0.23 m, i.e. the models produce a confident, wrong
layout (a mirrored room for `earswap`, a mis-rotated one for `yawshuffle`) rather than falling back to the mean, so
each cue is used on its own; only when both are broken does the output degrade to about prior level (0.73-0.78,
near the room-scale-aware prior). Dependence on directional geometry is therefore established through either cue
alone, which the joint control could not show.
