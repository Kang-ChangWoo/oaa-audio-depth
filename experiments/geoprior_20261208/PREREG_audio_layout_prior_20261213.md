# Pre-registration: layout prior fed by the audio model (2026-12-13, written before any result)

Handover session (see `HANDOVER_20261213.md` at the repository root). Evaluation only: no training,
no new checkpoint. Budget: under 0.5 GPU-h on one card (inside the 2 GPU-h HEAR360 cap).

## Why

The 2026-12-13 audit found that the depth-only kNN prior (0.2749 m at 256x512) was compared with the
audio model (0.2652 m) while the prior received 24 sector means computed from each held-out image's own
ground-truth depth. That prior is an oracle. The fair version gets its 24 numbers from audio.

## What is compared (all on the same images, grid and metric)

- Split: Replica `data_0422/off3` **val**, 1,200 images, original depth files (not the float16 cache).
  Test is not touched.
- Grid and metric: 256x512, per-image cos-latitude x valid-mask weighted MAE in metres, mean over
  images (the `score_perimage.py` metric). Prior maps are produced at 64x128 and repeated 4x4.
- **A (audio):** `geoF_ctrlw4_det_s0` `best.pth` prediction. Replication: `geoF_ctrlw4_det_s1`
  (existing checkpoints, at most two seeds).
- **O (oracle prior):** `d_knn_aligned` from `layout_prior_check.py` unchanged (k 8, yaw-aligned,
  4,800 train maps), descriptor from held-out GT depth and mask.
- **P (audio-fed prior):** the same prior, same code, same train maps; the 24 sector means are taken
  from A's 256x512 prediction with every pixel counted (no GT depth and no GT validity mask at
  inference). No extra training, no tuning of k, sectors or alignment, no other prior variant.

## Sanity gates (run is void if they fail)

- A reproduces the archived per-image val scores of each run (mean within 0.001 m of 0.2652 for seed 0).
- O at 64x128 reproduces the archived 0.265060 m within 0.001 m.

## Decision rule, fixed now

Delta = P - A per image. Floor = 0.014 m (deterministic seed term used so far in this experiment).
Image-level paired bootstrap, 10,000 resamples, 95 % interval.

1. **Audio output holds structure the prior does not:** on both seeds the interval's lower end is
   above +0.014 m and all three val scenes have Delta > 0.
2. **Prior improves the audio output:** on both seeds the interval's upper end is below -0.014 m and
   all three val scenes have Delta < 0.
3. **Otherwise:** not separable at the floor. Reported as such, with the paired mean and interval.

Also reported, without a rule: O - A, P - O (the cost of using predicted instead of true layout), and
the mean absolute error of the 24 predicted sector means.

## Reading limits, fixed now

- P is a function of A's output, so it is not an independent audio-free baseline and cannot contain
  information that A lacks. Outcome 1 says "24 sector means plus retrieval lose detail that the audio
  output has"; it does not say where that detail comes from (audio cue or the decoder's learned prior).
- Outcome 2 would be a post-processing lead that still depends on the audio model, to be checked on
  test only after a new registration.
- Three val scenes; image-level intervals do not cover scene-to-scene variation. Val only.
- Whatever the outcome, no new GPU training is opened by this check alone.
