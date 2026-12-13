# Pre-registration: direct regression of the 24 sector means from audio (written before any result)

Handover session (`HANDOVER_20261213.md`). **Status of this experiment:** the learned layout prior did
**not** meet its registered rule 1 (`PREREG_learned_layout_prior_20261213.md`: one val scene had the
opposite sign), and that verdict stands. HQ opened this run after that verdict as a **separate exploratory
experiment**. It is not a follow-up pass of that rule and does not revise it.

## Questions

1. Is a layout (24 sector means) regressed directly from audio more accurate than the layout read off the
   audio depth model's dense prediction?
2. Fed to the saved learned prior, does the regressed layout beat the audio depth model on the same val?

## What is trained (`layout_regress.py`)

- Trunk of `geoF_ctrlw4_det_s{0,1}` (`best.pth`), dense decoder bypassed, plus a small fresh head on the
  16x32 ray-token lattice that outputs the 24 means. Target: the 24 GT means (GT validity mask), L1.
- Fixed in advance: 6 epochs over the 4,800 train items, batch 3 x accumulation 11, AdamW, head 5e-4,
  trunk 5e-5, 60 warm-up steps then cosine, bf16, grad clip 1.0, no observation masking. **Last weights;
  val is not used for selection or tuning.** Regressor seed s starts from audio seed s. Seeds 0 and 1.
- The prior is the saved `layout_prior_learned_s{0,1}` weights, unchanged.
- Budget: at most 4 GPU-h in total (2 per seed). A run projected over 2 GPU-h is stopped and reported.

## Sanity gates (enforced in code: failure -> `_INVALID.json`, exit code 3)

- The audio run reproduces the mean of its archived per-image val scores within 0.001 m.
- Each saved prior, fed the GT means, reproduces its stored val score (0.2303 / 0.2276 m) within 0.001 m.

## Reported (Replica off3 val, 1,200 images; test not touched), each by scene

- Layout error: per image, mean absolute error of the 24 means against GT, for (R) the regressor,
  (D) the dense prediction with every pixel counted, (Dm) the dense prediction with the GT validity mask.
- Final MAE (256x512, table metric): the prior fed with R, with D, with GT (upper bound), and audio A.

## Decision rules, fixed now (image-level paired bootstrap, 10,000 resamples, 95 %)

1. **Layout is more accurate:** on both seeds the interval of (D error - R error) has its lower end above
   0 and all three val scenes agree. D is the inference-legal comparison; Dm is reported as the stricter
   reference (it borrows the GT mask) without a rule.
2. **Beats the audio model:** in all four (regressor seed, prior seed) pairs the interval of A - L_R has
   its lower end above +0.014 m (the floor used so far) and all three val scenes agree. Only then is a
   test-split confirmation registered.
3. **If rule 2 fails, this line is closed** (HQ decision of 2026-12-13), whatever rule 1 says.

## Reading limits

- The regressor starts from the dense audio model's trunk: it is not independent of that model, and 6
  fine-tuning epochs is a budget, not convergence. A failure of rule 1 therefore does not show that a
  from-scratch layout regressor cannot do better.
- No checkpoint or hyper-parameter is chosen on val here. Val did inform the design of this line (the
  earlier prior comparisons were read on it) and the audio `best.pth` is val-selected, so a val win would
  still need the test confirmation above.
- Three val scenes; image-level intervals do not cover scene-to-scene variation.
