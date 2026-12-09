# NEXT_TARGET — one bottleneck (updated 2026-12-09, after the direction reset)

**Main setting: full pairs (Replica off3, `oaa_r8_fin` test 0.2368 m). Bottleneck: placing ranges in the right direction at the 11-90 degree scale.**

Evidence (val, existing checkpoints, `experiments/geoprior_20261208/err_scale_decomp.py` and `range_oracle.py`):
of 0.270 m, 0.011 m is arrangement inside 11-degree cells, and giving the model the exact range
distribution of the image changes nothing (0.268); the exact distribution per 90-degree sector gives
0.243. More observations (2 -> 8) reduce only the placement part (0.220 -> 0.159 m).

Next: one full-pair run with inter-channel phase input (`--pair-feat ipd`, reference recipe), read with
the same decomposition: does the 11-90 degree part shrink? Then design the placement module from that.
Weak point of the diagnostic: w1 ignores cos-latitude weights inside a cell and is an optimistic bound.

Stopped: every 1 / 5 / 10% pair run (see FAILED_DIRECTIONS.md). Method D stays on hold (HQ dedup).
