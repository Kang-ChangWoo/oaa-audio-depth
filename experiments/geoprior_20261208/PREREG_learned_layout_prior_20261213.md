# Pre-registration: learned depth-only layout prior (2026-12-13, written before any result)

Handover session (`HANDOVER_20261213.md`). Independent of the kNN comparison registered the same day
(`PREREG_audio_layout_prior_20261213.md`): that one asks whether the existing kNN prior survives when its
layout comes from audio; this one asks whether a stronger prior exists at all.

## Why

`NEXT_TARGET.md` leaves one decision open: a method that adds within-sector structure from scene priors,
or the diagnosis as the contribution. The only evidence on scene priors is kNN-8 / ridge at 64x128
(the 12-12 entry calls it a weak negative). A learned prior given the exact coarse layout is the upper
bound for any "coarse layout from audio + scene prior" method. If even that does not beat the audio
model, the method branch has no headroom on this data; if it does, the audio-fed version says how much
survives real layout error.

## What is trained

- `layout_prior_learned.py`: 24 sector means (8 azimuth sectors x whole / upper / lower) -> 256x512 depth,
  as a residual on the piecewise-constant map those means define. MLP stem + six upsampling conv blocks.
- Data: the 4,800 Replica off3 **train** GT depth maps only. No audio, no val or test map.
- Fixed in advance: 200 epochs, batch 32, AdamW 3e-4 / weight decay 1e-4, one-cycle schedule, loss = the
  table metric (cos-latitude x mask weighted L1), augmentation = mirror + yaw roll. **Last weights, no
  checkpoint selection, no tuning after seeing val.** Seeds 0 and 1. Budget about 1 GPU-h per seed
  (cap 3 GPU-h per seed; over that, stop and report).

## What is compared (Replica off3 val, 1,200 images, 256x512, table metric; test not touched)

- **A:** audio model `geoF_ctrlw4_det_s0` and `_s1` (`best.pth`).
- **L_O:** learned prior, 24 means from held-out GT depth and mask (oracle; upper bound).
- **L_P:** learned prior, 24 means from A's prediction, all pixels counted (no GT at inference).
- **Diagnostic row, no rule (added before any learned-prior result, after the kNN result showed the
  24 audio-derived means are off by 0.30 m):** L_P with the GT validity mask applied to A's prediction
  when taking the means (still no GT depth). It separates "invalid pixels pollute the means" from
  "the predicted layout is wrong".
- Reference rows, no rule: kNN oracle 0.2749 m and the kNN audio-fed result of the other registration.

## Decision rule, fixed now (floor 0.014 m; image-level paired bootstrap, 10,000 resamples, 95 %)

A pair = (prior seed, audio seed); four pairs.

1. **Headroom exists:** in all four pairs the interval of A - L_O has its lower end above +0.014 m and
   all three val scenes agree in sign.
2. **Headroom is realised from audio:** the same condition for A - L_P. Only then is a test-split
   confirmation registered (new registration first).
3. **No headroom at this prior family and data size:** rule 1 fails. Stated with its limit: 12 training
   scenes; a prior trained on many more rooms is not tested here.

Rule 1 passing while rule 2 fails means the limit is the accuracy of the 24 audio-derived means, which
is then the quantity to work on; no training run is opened from this result alone.

## Reading limits

- L_O sees the held-out image's own GT means: it is an upper bound, never a comparable method row.
- L_P depends on the audio model's output (not an audio-free baseline) and was trained on exact means,
  so it meets a train / test mismatch in its input; a failure of rule 2 may partly be that mismatch.
- Three val scenes; image-level intervals do not cover scene-to-scene variation.
