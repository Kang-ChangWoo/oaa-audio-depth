# Two more missing rows of the HEAR360 manuscript: coarse readout (A3) and layout prior on test (A9)

Registered 12-15 16:24 KST (Mac date output), before any number of these rows. Session hear360-b; claim table
`paper/CLAIMS.md`. The hear360 session holds rows 1-6 (`experiments/diagrows_20261215/`); no overlap. Stored
checkpoints, eval only, no training, cap 1 GPU-h for both.

## Row 7 (claim A3): are coarse direction summaries read well outside one model on Replica val?
The draft states left-right and front-back hemisphere contrasts with R2 0.962 and 45-degree sector offsets with 0.910,
from 250 val images of one OAA checkpoint. `coarse_readout.py` computes the same summaries (cos-latitude x
valid mask, sector mean minus image mean, pooled over the four headings) for the six benchmark families at 8
observations on all of Replica val, Replica test and MP3D test. Controls: train-mean depth map (no audio); the OAA
prediction at the next position of the same scene (wrong echo).
- T: "read well" holds for a family on a test set if mean hemisphere R2 >= 0.80 and mean sector R2 >= 0.60.
- Claim kept for a data set if T holds for >= 5 of 6 families there and the wrong echo stays <= 0.30 on both. Otherwise the draft
  limits the sentence to the models and data sets where T holds.
- Also reported: R2 per scene (pooled R2 can come from scene-to-scene differences).
- Gate: MAE within 0.002 m of the archive per run; `geoF_ctrlw4_det_s0` on the draft's 250 val images reproduces
  0.962 / 0.962 / 0.910 within 0.005. Else INVALID, exit 3.
- Not blind: row 3 showed lower low-order skill on MP3D (0.64 / 0.49 at orders 0 / 1), so a failure there is likely.

## Row 8 (claim A9): does the audio output beat the audio-fed layout prior on the test split?
Known on val only (9ac02c7): prior minus audio +0.098 / +0.083 m for OAA seeds 0 / 1. Same code path, same prior
(yaw-aligned kNN, k 8, 4,800 train maps), same two checkpoints, Replica test.
- Rule 1 of `PREREG_audio_layout_prior_20261213.md`, unchanged: supported if on both seeds the paired interval's lower end is above
  +0.014 m and all three test scenes are positive. Otherwise A9 stays limited to val.
- Description: the same with the GT validity mask in the 24 sector means (removes the penalty of predicted depth in holes), and
  the oracle prior fed by GT sector means.
- Gate: audio test MAE within 0.001 m of the archive; val rerun within 0.001 m of the archived audio and prior values.
- Reading limit, unchanged: the prior is a function of the audio output, so this says "24 sector means plus retrieval lose
  structure the output has", not where that structure comes from.

Limits of both: one checkpoint per family in row 7, two seeds in row 8; three Replica and nine MP3D test scenes; simulated echoes.
