WIN: 0

# Receiver-position block intervals

Paired test MAE is in metres. Each contrast uses minuend minus subtrahend in the listed file order. Both 95% percentile intervals use 5,000 resamples with seed 0. The image bootstrap samples paired image differences. The block bootstrap samples receiver positions with all four views together. This measures test-sample uncertainty for fixed checkpoints.

The analysis verifies the actual loader indices before grouping. Replica `off3` test and validation each have 300 four-yaw positions in three scenes. MP3D test has 900 four-yaw positions in nine scenes, in the order of the committed test keys. Each group has one scene, one receiver position and yaw slots 0–3. The Row 8 JSON stores both arms under each run key. The scorer checks sequential image indices before saving.

The verdict compares each interval's relation to zero and to the applicable yardsticks recorded in `block_ci.json`. The warm-up-eight SSL seed-one companion uses the source interval from verdict 17 to check the joint two-seed statement. The claim table repeats draft contrasts without quoting additional intervals.

| Contrast | Files (minuend, subtrahend) | n images | n positions | Mean (m) | Image 95% CI (m) | Block 95% CI (m) | Verdict |
|---|---|---:|---:|---:|---|---|---|
| B scratch warm-up 4, seed 1 minus seed 0 | `devB_S_p100_s1`<br>`devB_S_p100_s0` | 1200 | 300 | +0.01382 | [+0.01193, +0.01574] | [+0.01038, +0.01738] | kept |
| Constant phase planes vs scratch, warm-up 8 | [`geoF_ctrl_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ctrl_det_s0__perimage_test_best.json)<br>[`geoF_ipdmean_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ipdmean_det_s0__perimage_test_best.json) | 1200 | 300 | +0.00894 | [+0.00689, +0.01096] | [+0.00488, +0.01293] | kept |
| Replica retrieval minus audio, seed 0 | [`row8.json / prior`](../../../experiments/readrows_20261215/results/row8.json)<br>[`row8.json / audio`](../../../experiments/readrows_20261215/results/row8.json) | 1200 | 300 | +0.11864 | [+0.11291, +0.12437] | [+0.10720, +0.13055] | kept |
| Replica retrieval minus audio, seed 1 | [`row8.json / prior`](../../../experiments/readrows_20261215/results/row8.json)<br>[`row8.json / audio`](../../../experiments/readrows_20261215/results/row8.json) | 1200 | 300 | +0.10597 | [+0.10100, +0.11106] | [+0.09613, +0.11631] | kept |
| MP3D retrieval minus audio, oaa_r8_fin | per-image scores unavailable<br>`ref_mp3d_oaa_r8_fin`<br>[aggregate only](../../../experiments/readrows_20261215/results/row11.json) | 3600 | 900 | +0.049 (quoted) | [+0.047, +0.051] (quoted) | — | not computable |
| MP3D retrieval minus audio, oaa_r8_yf | per-image scores unavailable<br>per-image scores unavailable<br>[aggregate only](../../../experiments/readrows_20261215/results/row11.json) | 3600 | 900 | +0.061 (quoted) | [+0.059, +0.064] (quoted) | — | not computable |
| Frozen pretrained decoder vs scratch, 10% pairs | [`geoA_a1_p01_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoA_a1_p01_det_s0__perimage_test_best.json)<br>[`geoA_a2_p01_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoA_a2_p01_det_s0__perimage_test_best.json) | 1200 | 300 | +0.01253 | [+0.00818, +0.01676] | [+0.00536, +0.01979] | kept |
| Fine-tuned pretrained decoder vs scratch, 10% pairs | [`geoA_a1_p01_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoA_a1_p01_det_s0__perimage_test_best.json)<br>[`geoA_a3_p01_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoA_a3_p01_det_s0__perimage_test_best.json) | 1200 | 300 | +0.01134 | [+0.00742, +0.01526] | [+0.00512, +0.01779] | kept |
| Frozen vs fine-tuned pretrained decoder, 10% pairs | [`geoA_a3_p01_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoA_a3_p01_det_s0__perimage_test_best.json)<br>[`geoA_a2_p01_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoA_a2_p01_det_s0__perimage_test_best.json) | 1200 | 300 | +0.00119 | [-0.00327, +0.00533] | [-0.00602, +0.00742] | kept |
| Raw phase vs scratch, warm-up 8 | [`geoF_ctrl_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ctrl_det_s0__perimage_test_best.json)<br>[`geoF_ipd_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ipd_det_s0__perimage_test_best.json) | 1200 | 300 | -0.04552 | [-0.04994, -0.04125] | [-0.05424, -0.03717] | kept |
| Relative-pose attention vs scratch, warm-up 8 | [`geoF_ctrl_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ctrl_det_s0__perimage_test_best.json)<br>[`geoF_relpose_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_relpose_det_s0__perimage_test_best.json) | 1200 | 300 | +0.00391 | [+0.00206, +0.00579] | [+0.00030, +0.00764] | kept |
| Weighted bilinear IPD vs scratch, warm-up 8 | [`geoF_ctrl_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ctrl_det_s0__perimage_test_best.json)<br>[`geoF_ipdw_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ipdw_det_s0__perimage_test_best.json) | 1200 | 300 | -0.02798 | [-0.03147, -0.02442] | [-0.03490, -0.02095] | kept |
| Weighted nearest IPD vs scratch, warm-up 4 | [`geoF_ctrlw4_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ctrlw4_det_s0__perimage_test_best.json)<br>[`geoF_ipdwnw4_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ipdwnw4_det_s0__perimage_test_best.json) | 1200 | 300 | +0.00093 | [-0.00146, +0.00320] | [-0.00357, +0.00537] | kept |
| Short-window STFT vs scratch, warm-up 8 | [`geoF_ctrl_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ctrl_det_s0__perimage_test_best.json)<br>[`geoF_dual_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_dual_det_s0__perimage_test_best.json) | 1200 | 300 | +0.01316 | [+0.01081, +0.01567] | [+0.00882, +0.01838] | changed |
| Short-window STFT vs scratch, warm-up 4 seed 0 | [`geoF_ctrlw4_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ctrlw4_det_s0__perimage_test_best.json)<br>[`geoF_dualw4_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_dualw4_det_s0__perimage_test_best.json) | 1200 | 300 | +0.00725 | [+0.00532, +0.00923] | [+0.00355, +0.01117] | kept |
| Short-window STFT vs scratch, warm-up 4 seed 1 | [`geoF_ctrlw4_det_s1__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ctrlw4_det_s1__perimage_test_best.json)<br>[`geoF_dualw4_det_s1__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_dualw4_det_s1__perimage_test_best.json) | 1200 | 300 | -0.00394 | [-0.00694, -0.00075] | [-0.00979, +0.00212] | changed |
| Geometric pretext vs plain masking, standard rate | `devB_B0v2a_p100_s0`<br>`devB_B1v2a_p100_s0` | 1200 | 300 | +0.03668 | [+0.03343, +0.04008] | [+0.03011, +0.04365] | kept |
| Pooled SSL vs scratch, warm-up 8 seed 0 | [`geoF_ctrl_det_s0__perimage_test_best.json`](../../../experiments/geoprior_20261208/results/geoF_ctrl_det_s0__perimage_test_best.json)<br>`devB_B1v2a_wu8_p100_s0` | 1200 | 300 | +0.01057 | [+0.00853, +0.01276] | [+0.00659, +0.01485] | kept |
| Pooled SSL vs scratch, warm-up 8 seed 1 (companion pair) | `devB_S_wu8_p100_s1`<br>`devB_B1v2a_wu8_p100_s1` | 1200 | 300 | +0.07625 | [+0.07144, +0.08117] | [+0.06693, +0.08598] | kept |
| MP3D SSL vs scratch, seed 0 | `devB_S_mp3d_s0`<br>`devB_B1v2a_mp3d_s0` | 3600 | 900 | -0.00444 | [-0.00665, -0.00229] | [-0.00881, -0.00032] | kept |

## Verdict changes

- **Short-window STFT vs scratch, warm-up 8.** Image [+0.01081, +0.01567], block [+0.00882, +0.01838]. Changed relation to +0.0089 m (above → includes).
- **Short-window STFT vs scratch, warm-up 4 seed 1.** Image [-0.00694, -0.00075], block [-0.00979, +0.00212]. Changed relation to zero (below → includes).

## Scene-level results

Replica test has three scene clusters, too few clusters for an interval. MP3D test has nine scenes. Scene means are descriptive for both datasets.

- B scratch warm-up 4, seed 1 minus seed 0 (3 scenes, m) — apartment_2 +0.00453, frl_apartment_5 +0.02794, office_4 +0.00899.
- Constant phase planes vs scratch, warm-up 8 (3 scenes, m) — apartment_2 +0.01640, frl_apartment_5 -0.00274, office_4 +0.01316.
- Replica retrieval minus audio, seed 0 (3 scenes, m) — apartment_2 +0.05803, frl_apartment_5 +0.22033, office_4 +0.07756.
- Replica retrieval minus audio, seed 1 (3 scenes, m) — apartment_2 +0.05898, frl_apartment_5 +0.18825, office_4 +0.07069.
- Frozen pretrained decoder vs scratch, 10% pairs (3 scenes, m) — apartment_2 +0.01564, frl_apartment_5 +0.01423, office_4 +0.00772.
- Fine-tuned pretrained decoder vs scratch, 10% pairs (3 scenes, m) — apartment_2 +0.01132, frl_apartment_5 +0.03268, office_4 -0.00998.
- Frozen vs fine-tuned pretrained decoder, 10% pairs (3 scenes, m) — apartment_2 +0.00432, frl_apartment_5 -0.01845, office_4 +0.01770.
- Raw phase vs scratch, warm-up 8 (3 scenes, m) — apartment_2 -0.00643, frl_apartment_5 -0.11681, office_4 -0.01331.
- Relative-pose attention vs scratch, warm-up 8 (3 scenes, m) — apartment_2 +0.00887, frl_apartment_5 +0.00467, office_4 -0.00180.
- Weighted bilinear IPD vs scratch, warm-up 8 (3 scenes, m) — apartment_2 -0.00699, frl_apartment_5 -0.07766, office_4 +0.00072.
- Weighted nearest IPD vs scratch, warm-up 4 (3 scenes, m) — apartment_2 +0.00226, frl_apartment_5 -0.00632, office_4 +0.00684.
- Short-window STFT vs scratch, warm-up 8 (3 scenes, m) — apartment_2 +0.01932, frl_apartment_5 +0.00544, office_4 +0.01472.
- Short-window STFT vs scratch, warm-up 4 seed 0 (3 scenes, m) — apartment_2 +0.00249, frl_apartment_5 +0.00994, office_4 +0.00933.
- Short-window STFT vs scratch, warm-up 4 seed 1 (3 scenes, m) — apartment_2 +0.00469, frl_apartment_5 -0.02428, office_4 +0.00777.
- Geometric pretext vs plain masking, standard rate (3 scenes, m) — apartment_2 +0.01144, frl_apartment_5 +0.06947, office_4 +0.02912.
- Pooled SSL vs scratch, warm-up 8 seed 0 (3 scenes, m) — apartment_2 +0.01455, frl_apartment_5 +0.00324, office_4 +0.01392.
- Pooled SSL vs scratch, warm-up 8 seed 1 (companion pair) (3 scenes, m) — apartment_2 +0.02973, frl_apartment_5 +0.15233, office_4 +0.04668.
- MP3D SSL vs scratch, seed 0 (9 scenes, m) — 8WUmhLawc2A +0.00004, EDJbREhghzL +0.00053, HxpKQynjfin +0.00612, Z6MFQCViBuw -0.01454, gTV8FGcVJC9 -0.01207, pLe4wQe7qrG +0.00312, q9vSo1VnCiC -0.00348, sT4fr6TAbpF -0.00492, uNb9QFRL6hY -0.01474.

## Addendum (2026-12-16): MP3D retrieval contrasts (row 11), previously "not computable"
Per-image errors from the row-11 off-repo files (`row11_<run>.npz`, keys `audio`, `prior`, `prior_gtmask`; 3600 MP3D test images in index order, 900 positions of 4 yaws). Difference = prior − audio (positive: the audio output is better). 5000 resamples, seed 0. Results `results/block_ci_mp3d_row11.json`.
| run | contrast | mean (m) | image 95 % CI | position-block 95 % CI | verdict |
|---|---|---:|---|---|---|
| oaa_r8_fin | prior − audio | +0.0488 | [+0.0468, +0.0508] | [+0.0452, +0.0525] | kept |
| oaa_r8_fin | prior (GT mask) − audio | +0.0514 | [+0.0492, +0.0536] | [+0.0474, +0.0555] | kept |
| oaa_r8_yf | prior − audio | +0.0614 | [+0.0592, +0.0636] | [+0.0571, +0.0657] | kept |
| oaa_r8_yf | prior (GT mask) − audio | +0.0640 | [+0.0616, +0.0664] | [+0.0594, +0.0687] | kept |
| hop160_fin_r8_mp3d_s0 (weak repeat) | prior − audio | +0.0648 | [+0.0624, +0.0673] | [+0.0608, +0.0689] | kept |
| hop160_fin_r8_mp3d_s0 | prior (GT mask) − audio | +0.0632 | [+0.0606, +0.0658] | [+0.0587, +0.0678] | kept |
| hop160_fin_r8_mp3d_s1 (weak repeat) | prior − audio | +0.0653 | [+0.0626, +0.0680] | [+0.0604, +0.0702] | kept |
| hop160_fin_r8_mp3d_s1 | prior (GT mask) − audio | +0.0628 | [+0.0601, +0.0658] | [+0.0577, +0.0681] | kept |
All block intervals exclude 0 and lie above the 0.0301 m MP3D 8-channel seed gap. Final count of the registered analysis: 26 contrasts computed, 24 verdicts kept, 2 weakened (short-window STFT, see above). The caveat of the handover still applies: on MP3D the gap is the same size for weak repeats, so it does not separate echo reading from the decoder.
