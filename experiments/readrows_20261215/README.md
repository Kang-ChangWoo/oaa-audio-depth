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

# Row 11 (claim A9 on MP3D): does the audio output beat the audio-fed layout prior there too?
Registered 12-15 19:44 KST (Mac date output), before any number of this row. Session hear360-b. The claim table listed "MP3D" as the missing row
of A9; the earlier report line "no row left that needs no approval" was wrong, because the cost of this one had not been checked. Eval only, no
training, cap 1 GPU-h. `layout_prior_mp3d.py`.
- Prior unchanged from row 8 (24 sector means of the prediction, yaw-aligned kNN, k 8, 64x128 maps repeated 4x4); library = all MP3D train maps
  (28,800, 72 scenes; maps without any valid pixel dropped and counted). MP3D test, 3,600 images, 9 scenes, 8 channels.
- Checkpoints for the rule: `oaa_r8_fin` (published, a selected one, row 4) and `oaa_r8_yf` (another recipe, independently trained). These are not two
  seeds of one recipe. Description only: `hop160_fin_r8_mp3d_s0`, `_s1`, the first two repeats of the published recipe (test MAE about 0.99 m).
- Rule: A9 holds on MP3D if, for both rule checkpoints and in both forms (sector means over all predicted pixels as registered in row 8, and with
  the GT validity mask), the paired interval's lower end of prior minus audio is above +0.0186 m (MP3D seed floor, row 4) and at least 7 of 9 scenes are
  positive. The mask form is required here because row 8 showed that a little under half of the Replica gap was the treatment of pixels
  without ground truth. Otherwise A9 is written for Replica only, with the MP3D numbers next to it.
- Also reported: the oracle prior (GT sector means) and the train-mean map, same metric.
- Gate: audio MAE within 0.002 m of the value in `diagrows_20261215/results` for every run (readings_row4 for the repeats). Else INVALID, exit 3.
- Known before: the audio output has almost no skill above azimuthal order 3 on MP3D (0.028 / 0.042), and 24 sector means carry orders up to 3 or 4.
  A fail is therefore plausible. It would fit A1, not contradict it.
- Reading limit as in row 8: the prior is a function of the audio output; this does not say whether the structure comes from echo or decoder.

## Result of row 11 (12-15 20:29 KST, Mac date output; all gates passed; n1 card 6, 0.71 GPU-h, card released)
**Rule met for both checkpoints and both forms -> A9 holds on MP3D test.** All 28,800 train maps had valid pixels and were used. `results/row11.json`.
| MP3D test, 8 channels | audio | audio-fed prior | prior minus audio (CI) | with validity mask (CI) | scenes positive |
|---|---|---|---|---|---|
| `oaa_r8_fin` (rule) | 0.7467 | 0.7954 | +0.0488 (0.0468..0.0508) | +0.0514 (0.0492..0.0536) | 9 of 9, both forms |
| `oaa_r8_yf` (rule) | 0.7035 | 0.7649 | +0.0614 (0.0592..0.0635) | +0.0640 (0.0617..0.0664) | 9 of 9, both forms |
| repeat s0 (description) | 0.9975 | 1.0624 | +0.0648 (0.0623..0.0673) | +0.0632 (0.0607..0.0657) | 9 of 9, both forms |
| repeat s1 (description) | 0.9914 | 1.0567 | +0.0653 (0.0626..0.0681) | +0.0628 (0.0600..0.0656) | 9 of 9, both forms |
- The validity mask does not explain the gap on MP3D, unlike part of it on Replica.
- **The gap is not a measure of how well a model reads the echo.** The two weak repeats (0.25 to 0.29 m worse MAE) show a gap as large as the good checkpoints. The row
  supports only "sector means plus retrieval lose structure the output has". Part of the gap can also be the cost of the retrieval itself (eight maps
  averaged at 64x128); this row does not separate the two.
- The oracle prior (GT sector means) scores 0.5853 m, better than the audio output by 0.161 / 0.118 m in all nine scenes. On Replica test the oracle was worse
  than the audio output. So on MP3D correct sector means alone would remove more error than everything the output adds beyond them, in line with row 7 (coarse
  placement is not read well on MP3D). The oracle uses ground truth and is not a reachable method.
- Train-mean map: 1.1848 m.
- Added 12-15 21:22 KST, after the result: row 10 measured a larger MP3D seed gap at 8 channels (0.0301 m, BatVision) than the 0.0186 m floor registered here.
  The registered verdict is unchanged, and all interval lower ends (0.0468 m and up) are above 0.0301 m as well.
