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

## Result of rows 1 and 2 (12-15 15:26 KST; all gates passed; n1 cards 4 and 5, about 0.5 GPU-h in total)

**Row 1.** G1 and G2 met: the pattern holds for 6 of 6 families on Replica test, Replica val and MP3D test. **But C
fires: both controls satisfy it too, on every split.** The train-mean map, which hears nothing, has the same
shape (Replica test: 0.8 % inside 11 deg, 33 % at 11-90 deg, GT image distribution gains -0.1 %), and so has the wrong
echo. The decomposition therefore describes how depth errors of any smooth map are laid out in these rooms. It does
not identify a bottleneck of audio models, and the draft must not use it that way.
Also: on MP3D, giving the model the true image-wide depth distribution makes MAE WORSE for all six families (0.747
-> 0.846 m for OAA). A rank-preserving substitution is not an upper bound on MAE (correct values at wrong places cost
more L1 than hedged values), so "substitution barely helps" does not show that range content is fine.

Post hoc, not registered: error removed relative to the mean map, OAA, by band (inside 11 / 11-45 / 45-90 / 90-image
/ range content): Replica test -58 / 45 / 72 / 64 / 74 %; MP3D test -9 / 26 / 32 / -36 / 50 %. This motivates row 3.

**Row 2.** H1 not met (Replica test: physical labels 0.0077 m worse, CI 0.0056..0.0100, scene signs mixed; below the floor). H2: no
supported effect (gains al -0.025, ar +0.017, cb +0.005, fr +0.009, fs +0.001, ss -0.010; mean -0.0005 m; null pair fb
0.004 m). The swapped labels do not measurably change the accuracy of the generic model, so the draft's baselines
stand with a disclosure. The limit: one seed per pair.
The yaw-sign check does not repeat cleanly on MP3D (n 1200): slots 1 / 3 give +0.09 with the dataset sign, but slots 0 / 2,
where both signs agree, give -0.01, so there the statistic has no positive reference. `side_check.py` looks at this per scene.

## Row 3. Where does audio add skill, by azimuthal order? (registered 12-15 15:28 KST, before any number of it)
Row 1 shows the draft needs a quantity a deaf predictor cannot satisfy. Skill over the train-mean map is 0 for that map by
construction. T-D (12-14) measured it for OAA on Replica val only. Here: six families at 8 channels on Replica test and MP3D
test (`skill_spectrum.py`), plus the wrong echo, plus OAA and BatVision at 2 channels.
- S1 (Replica test) / S2 (MP3D test): a model holds if skill(orders <= 3) > 0, exceeds skill(orders >= 4) by >= 0.10, and the gap is
  >= 0.10 in all 3 Replica scenes / at least 7 of 9 MP3D scenes. Met if >= 5 of 6 families hold AND the wrong echo does not.
- S3: from 2 to 8 channels, skill rises more at orders <= 3 than at >= 4, for OAA and BatVision, on both datasets.
- Met -> this replaces the decomposition as the draft's central measurement. Not met on a dataset -> the claim is limited to
  where it holds. It shows where skill is, not why: low orders may be easier for any predictor that uses the echo.
- Known before: T-D on val; row 1 above on the same checkpoints in another metric. Not blind to the likely direction.
