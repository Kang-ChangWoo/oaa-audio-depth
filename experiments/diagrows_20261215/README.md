# Two missing rows of the HEAR360 manuscript (registered 12-15 15:04 KST, Mac date output)

Manuscript: `docs/HEAR360_DIAGNOSTIC_DRAFT.md`; claim table: `paper/CLAIMS.md`. Eval only, stored checkpoints,
no training. Cap 3 GPU-h per row.

## Row 1. Is the diagnosis a property of one model on one dataset?
The draft's central claim (error is placement at 11-90 degrees, not fine arrangement and not the image-wide
depth distribution) rests on OAA checkpoints, Replica, validation. A reviewer asks for other models, the
second dataset and a control first. `diag_score.py` computes the draft's quantities in one pass for all six
benchmark families at 8 observations on Replica test and val and MP3D test, plus two controls: the train-mean
depth map (no audio) and the OAA prediction at the next position of the same scene (wrong echo).

The pattern HOLDS for a checkpoint if all three are true: (a) arrangement inside 11-degree cells <= 10 % of
MAE; (b) substituting the GT depth distribution of the whole image lowers MAE by <= 10 %; (c) the 11-90
degree band is larger than the inside-11 and the 90-degree-to-image bands.
- G1: holds for >= 5 of 6 families on Replica test. G2: same on MP3D test. Met -> the draft may say so for that
  dataset. Not met -> the claim is limited in the draft to the models and dataset where it holds.
- C: if a control also satisfies the pattern, the pattern is not specific to audio models, and the draft has to
  say that the decomposition describes where error sits, not that it identifies an audio-specific bottleneck.

## Row 2. Every stored model was trained with 90 / 270 heading labels swapped. Does it matter?
The data turn the other way from the model's labels (`experiments/sph_20261214/README.md` section 6, `--yaw-flip`
in `train_oaa.py`). The manuscript does not mention it. Stored pairs, same arguments except the flag (checked in
`train_done.json`): Replica r8 `oaa_r8_yawflip` vs `oaa_r8_fin`; MP3D 4-channel `oaa_<mode>_yf` vs `_noyf` for al,
ar, cb, fs, ss, and fr (also batch 4x8 vs 8x4). MP3D mode fb uses headings 0 / 180 only, so both labels are the
same there: that pair is a null control for run-to-run noise.
- H1 (Replica test): a difference is supported if |mean| > 0.014 m, the image CI end nearest zero is beyond
  0.010 m, and all three scenes agree.
- H2 (MP3D test): supported in one direction if >= 5 of the 6 informative modes have that sign and the mean
  exceeds the |fb| null difference. Otherwise "no supported effect".
- If H1 or H2 supports better physical labels, the draft's baseline rows need a decision (stop and report). If
  not, the draft states the label error and this measurement.
- Data-only yaw-sign check repeated on MP3D (`yaw_sign_check_mp3d.py`, CPU).

Not blind: table-level MAEs were already in `compare.json` and were read before this text (Replica 0.2368 label vs
0.2445 physical; MP3D al 0.824 / 0.849, ar 0.829 / 0.812, label / physical), and the 16-image smoke test printed a few
numbers. New here: the pairs without an archive, paired intervals, scene signs, the null pair, all of row 1
beyond OAA val. Gate: mean MAE within 0.002 m of the archive where one exists, else INVALID and exit 3.
Limits: one training seed per family and per pair, non-deterministic runs, different recipes between families;
EchoDiffusion in its own environment at fp32; in-cell matching is an optimistic bound.
