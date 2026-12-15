# HEAR360 claim table (updated 12-15 16:08 KST)

Live manuscript: `docs/HEAR360_DIAGNOSTIC_DRAFT.md`. Earlier submission: the AAAI 2027 method paper (rejected). Commits are the ones that hold the evidence.
"Row n" = `experiments/diagrows_20261215/README.md`.

## A. Diagnostic draft
| # | claim | evidence (commit) | dataset | missing row |
|---|---|---|---|---|
| A1 | Audio skill over the mean map sits at azimuthal orders <= 3 and is small or absent above | rows 3 (2514ff9) and 5; first seen on val (c7746b4) | Replica test, MP3D test; six families, wrong-echo control. Replica retrainings: OAA 5 of 5, BatVision, ViT, ResNet 3 of 3 each, EchoDiffusion 2 of 2, **EchoScan 1 of 3** (row 6, L1 not met). MP3D retrainings: OAA 10 of 10 (row 9), BatVision and EchoScan 2 of 2 each (row 10) | MP3D seed 1 for ViT, ResNet (low value) and EchoDiffusion (about 10 GPU-h) |
| A2 | Error is concentrated in placement at 11-90 degrees | 051edd0, 35fe612; **withdrawn as a bottleneck claim** by row 1 (5de7b04): the no-audio mean map has the same shape | Replica, MP3D | none; kept as description |
| A3 | Coarse direction summaries are read well **on Replica only** (test: hemisphere R2 0.84-0.96, 45-degree sectors 0.61-0.93, 6 of 6 families). MP3D: 0 of 6, best 0.58 / 0.48 | 6202c27; row 7 (`experiments/readrows_20261215`) | Replica val and test, MP3D test; mean-map and wrong-echo controls | none for the limited claim |
| A4 | Extra headings buy mostly low orders | row 3 | **MP3D only**; Replica contradicts it for OAA | - |
| A5 | Phase planes, short-window STFT, relative-pose attention give no supported gain | d97f5e4, 45c2e90, 02e08c9 | Replica | seed 1 for raw phase and relative pose (about 8 GPU-h each); MP3D |
| A6 | Self-supervised encoder pretraining gives no consistent full-pair gain | 052dc32 (table), branch devB verdicts 13-18 | Replica; MP3D one pair in a non-published recipe | recipe-matched MP3D pair |
| A7 | An image-level interval excluding zero is not evidence; seed spread is 0.014-0.018 m on Replica | 052dc32, 45c2e90 | Replica | none |
| A8 | MP3D seed floor | row 4: 0.0186 m, four 4-channel pairs; row 10: 0.0301 m (BatVision) and 0.0083 m (EchoScan) at 8 channels | MP3D 4 and 8 channels | 8 channels, for a recipe that trains reliably |
| A9 | Audio output holds structure that a layout prior fed by the same audio loses (test +0.119 / +0.106 m; +0.068 / +0.058 m with the validity mask; MP3D test +0.049 / +0.061 m, +0.051 / +0.064 m with the mask). The gap does not track echo reading: weak MP3D repeats show the same size | 9ac02c7; rows 8 and 11 (`experiments/readrows_20261215`) | Replica val and test, two seeds; MP3D test, two recipes plus two repeats | whether the structure comes from echo or decoder |
| A10 | Swapped 90 / 270 heading labels do not change the generic model measurably | row 2 (5de7b04), exact sign check (2514ff9) | Replica 1 pair, MP3D 6 pairs | second seed on Replica 8 channels |
| A11 | Ambisonic order 5 beats binaural from the same render by 0.085 m (motivation only) | 0a8b89e | Replica, one seed | not needed for the draft |

## B. Claims of the earlier method paper, if reused
| # | claim | status | missing row |
|---|---|---|---|
| B1 | Best on MP3D with 4 and 8 channels | **not supported**: margins over EchoDiffusion 0.0079 / 0.0105 m are below the 0.0186 m seed floor; 10 of 10 stored repeats of the 8-channel recipe are 0.158 m or more worse than the published checkpoint (row 4) | a recipe that repeats: `oaa_r8_yf` scores 0.7035 m, one seed |
| B2 | Best on Replica with 8 channels | **not supported against EchoDiffusion** (row 6, L2): matched seeds give +0.0222 and +0.0033 m, mean 0.0128 m, below the registered 0.0183 m; EchoDiffusion is better in one of three scenes for both seeds. The published margin was 0.023 m | none planned; two seeds leave it unresolved |
| B3 | Geometry-aware association is what helps | not supported: the submission's own ablation without ray embedding and geometric bias keeps most of the gain (reviewer point); the geometry input carried swapped labels | ablation with physical labels |
| B4 | Improves monotonically with channels | Replica 0.289 -> 0.260 -> 0.237 m and MP3D 0.908 -> 0.785 -> 0.747 m on selected checkpoints | same caveat as B1 for MP3D 8 channels |

## C. Next missing rows, in order (updated 12-16 at handover; see `HANDOVER_MACMINI_20261216.md`)
1. Repeat `oaa_r8_yf` (MP3D 8 channels, seed 1), then the same recipe with the model's old labels. By file times 34-42 GPU-h per 40-epoch run.
   **Above the 10 GPU-h limit: needs approval.** Needed only if the paper claims performance; the diagnostic draft does not depend on it.
2. Done: EchoDiffusion seed 1 and the stored baseline seeds on Replica (row 6); OAA repeats (row 9), BatVision and EchoScan seed 1 on MP3D (row 10).
3. Within the 3 GPU-h row limit but low value: ViT and ResNet seed 1 on MP3D 8 channels (about 2.8 / 1.8 GPU-h). Not run (judgement in row 10).
4. Above the row limit: seed 1 for raw phase and relative pose (A5) and a second Replica pair for A10, about 8 GPU-h each; EchoDiffusion seed 1 on MP3D, about 10 GPU-h.
