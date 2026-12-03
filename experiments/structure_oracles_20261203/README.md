# GT-only structure oracles (cycle 7, 2026-12-03)

What does a depth map cost when only part of its structure is known? Replica off3 test, cos-latitude-weighted
per-image MAE (`gt_oracles.py`, no model involved):

| oracle | n = 120 subset | full test (1200) |
|---|---|---|
| train-mean map (prior) | 0.772 | 0.789 |
| + the image's true mean depth (room scale) | 0.774 | 0.773 |
| true per-elevation profile (rows) | 0.647 | 0.639 |
| true per-azimuth profile (cols) | 0.607 | 0.615 |
| OAA-CNN, clean input (subset) | 0.226 | 0.237 (compare.json) |
| OAA-CNN, 8 channels permuted with ONE fixed permutation (`chanshuffle`) | 0.505 | |
| OAA-CNN, per-sample derangement of the 4 yaw pairs + random L/R swap (`chanshuffle2`) | 0.784 | |
| BatVision, `chanshuffle` / `chanshuffle2` | 0.604 / 0.792 | |

Reading: knowing the room scale alone buys nothing (scalar = prior), and even the true elevation or azimuth
profile leaves 0.61-0.65 m. The fixed-permutation control of cycle 2 (0.505) therefore retained real 2-D
structure -- the fixed permutation `[5, 4, 2, 6, 7, 3, 1, 0]` keeps no pair intact, but a *fixed* relabelling
still presents the same four binaural pairs, so the model can recover part of the layout up to a frame change.
With the proper per-sample derangement both models fall to prior level (OAA 0.784, BatVision 0.792, f ~ 1.0):
**nothing of the simulation gain is channel-agnostic**. This corrects point 4 of `../simgap_oracle_20261203/README.md`
(written from the weak fixed-permutation control): in simulation the models' entire gain rides on the
channel-to-pose assignment, i.e. on directional geometry, which is exactly what the real captures fail to carry.
