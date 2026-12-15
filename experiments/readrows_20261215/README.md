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

## Results (12-15 16:43 KST, Mac date output; gates passed; n1 card 4, about 0.28 GPU-h in total)
Two loader errors interrupted row 7 (EchoScan's loader has no sample index; `data_mp3d` imports a helper the public clone lacks). Fixed and
only the missing cells rerun (`run_rest.sh`); for runs without a table archive the gate uses the value in `diagrows_20261215/results`. Criteria unchanged.

**Row 7.** Hemisphere R2 / 45-degree sector R2:
| | Replica val | Replica test | MP3D test |
|---|---|---|---|
| OAA | 0.957 / 0.899 | 0.964 / 0.929 | 0.583 / 0.483 |
| EchoDiffusion | 0.929 / 0.869 | 0.944 / 0.903 | 0.570 / 0.463 |
| BatVision | 0.936 / 0.860 | 0.946 / 0.897 | 0.425 / 0.321 |
| ViT | 0.933 / 0.871 | 0.940 / 0.894 | 0.283 / 0.207 |
| ResNet | 0.786 / 0.664 | 0.839 / 0.775 | 0.267 / 0.171 |
| EchoScan | 0.909 / 0.762 | 0.893 / 0.611 | 0.018 / 0.020 |
| mean map, no audio | 0.054 / 0.060 | 0.052 / 0.067 | 0.016 / 0.017 |
| OAA, echo of the next position | -0.853 / -0.722 | -0.928 / -0.714 | -0.363 / -0.333 |
| T holds for | 5 of 6 | 6 of 6 | **0 of 6** |
The claim is kept for Replica and not for MP3D. It is not a scene-to-scene artefact on Replica (median per-scene R2 for OAA 0.975 / 0.949); on MP3D OAA
ranges from 0.35 / 0.24 to 0.72 / 0.60 over nine scenes. EchoScan on MP3D is at mean-map level on these summaries.
Correction to the draft: left-right and front-back R2 are equal by construction (pooled over four headings a quarter turn apart), so "0.962 for both" was one
number, not two. Not established: why MP3D is worse (training recipe, scene size, data); the published MP3D OAA checkpoint is a selected one (row 4).

**Row 8.** Rule met on test for both seeds -> **A9 holds on Replica test.**
| test | audio | audio-fed prior | prior minus audio (CI) | per scene | with validity mask |
|---|---|---|---|---|---|
| seed 0 | 0.2377 | 0.3564 | +0.1186 (0.1129..0.1244) | +0.058 / +0.220 / +0.078 | +0.0684 (0.0653..0.0716) |
| seed 1 | 0.2560 | 0.3620 | +0.1060 (0.1010..0.1112) | +0.059 / +0.188 / +0.071 | +0.0580 (0.0551..0.0610) |
A little under half of the gap is the treatment of pixels without ground truth (largest in frl_apartment_5). With the mask all scenes stay positive (smallest
+0.040). The oracle prior (GT sector means) scores 0.2796 m, worse than the audio output by 0.042 / 0.024 m; for seed 1 one scene is a tie (-0.002).
