# Echo fit: does the measured echo say how to correct the predicted depth? (HEAR360 B, parts B + C)

> **Status (12-15 15:31 KST): E1 read CLOSED by the registered rule, but the test did not exercise part B.** The echo model
> had learned no direction (implementation defect, found after scoring). Closed as run: correction by delay only.
> Not a negative result on direction-resolved echo fitting. See 'E1 result' at the end.

Registered 2026-12-15 (12-15 15:01 KST, Mac date output), before any number of it exists. Assignment NA1215.
Input stays the binaural 8-channel echo (one ear pair at 4 headings). Ambisonics is neither input nor
target; only its principle (a directional field as spherical functions seen through a rotated ear) is used.

## Idea
The reference model reads depth from echoes in one pass and never checks its answer against the echo.
Here the link runs the other way. A forward model turns a depth map into the echo each ear should hear:
every direction contributes at the delay fixed by its range, weighted by the ear's response for that
direction and band. The misfit to the measured echo is then used to correct the depth map.
- Part B: field conditioned on direction, band and time (ear response = learned spherical function, rotated
  by the PHYSICAL headings 0 / 270 / 180 / 90 deg in the ERP convention, not the model labels).
- Part C: delay is not learned, it is 2 x range / c; energy depends on range through spreading and a small
  learned per-ray reflectance.

## Nearest prior work (checked 12-15; reading depth marked)
| work | what it does | difference |
|---|---|---|
| Iseringhausen & Hullin, ACM TOG 2020, arXiv 1809.08044 [abstract only, PDF not retrievable] | NLOS geometry by rendering the transient and optimising the surface | light, analytic renderer, from scratch per scene; no network prediction to correct |
| Brodjian et al., arXiv 2605.24195 [abstract only] | fits a height field to one imaging-sonar frame by differentiable ray tracing; reports that a supervised CNN wins in-distribution | imaging sonar has many beams; we have about 4 directional measurements, so we start from a network prediction and learn the forward model on the train scenes |
| Reed et al., ACM TOG 2023, arXiv 2306.09909 [about half read, rest by summary] | synthetic-aperture sonar, analytic scatterer model with directivity, occlusion, normals; neural field per scene | many positions, coherent signal, no multipath; we have one position, envelopes, strong late reflections |
| Wang et al. (DiffRIR), arXiv 2406.07532 [partly read; method by summary] | fits reflectance and source directivity to impulse responses, geometry GIVEN | inverse unknown: here the geometry is the unknown |
| Zhu et al., arXiv 2207.01136 [paper read] | same 4-heading binaural rig, echo (+RGB) to depth | one direction only; no module predicts the echo from depth |
Five searches found no paper that corrects a network's echo-depth prediction by re-synthesising the
binaural echo. Not found, not proven absent.

## Difference from our closed items
- Echo energy profile read AS the depth histogram, heading profile as range support (closed): those equate
  energy with geometry. Here reflectance, directivity, spreading and late reflections are modelled, and
  only the misfit is used.
- Delay-indexed spherical read on frozen tokens (closed with a scope limit): changed how features are read. Here
  no feature or read-out of the reference changes.
- Range-profile / scale corrector, fine-arrangement prior (closed): those change which ranges appear or
  detail inside 11 deg. Here the correction moves ranges between directions at 22.5 deg spacing.

## First test E1 (at most 0.5 GPU-h in total, seed 0)
Reference prediction d0 = `geoF_ctrlw4_det_s0` best weights (test 0.2377 m), frozen.
1. Measured echo E: log band energy of each channel, bands 1-2 / 2-4 / 4-8 / 8-16 kHz, Hann window 192
   samples, hop 35 samples (0.125 m of range), 0-10 m. Delay origin from the direct sound, checked on train.
2. Forward model S(depth): rays on a 64 x 128 ERP grid; stored z-depth -> range by the per-pixel factor;
   per-ray reflectance from a small MLP (log range, elevation, incidence from the local depth gradient,
   local roughness); ear response as spherical harmonics to order 3 per ear and band; solid-angle weight;
   spreading; soft assignment to delay bins; then a small 1-D convolution along delay for late
   reflections. Output: mean and variance of log energy. At most 200k parameters.
3. Trained on the 12 train scenes with ground-truth depth; invalid pixels are filled with d0, because
   no mask is available at test time. No val / test depth enters training.
4. Correction: d = d0 x exp(up(delta)), delta on an 8 x 16 grid, starting at 0; minimise
   misfit(S(d), E) + lambda x mean(delta^2), 60 Adam steps. lambda in {0.1, 1, 10} x a scale fixed on
   train, chosen on val MAE; test scored once at the chosen lambda. The ground-truth mask is used only in scoring.

Controls:
- d0 itself (the existing reference, same binaural input);
- E-shuf: same correction with the echo of another image of the same scene and another position;
- S-dirshuf: forward model retrained with ray directions permuted (delays kept), i.e. the shuffled basis;
- C-gen: generic corrector, parameters within 5 %, reads (d0, E) and outputs delta directly, trained with
  the depth loss on train scenes with smooth random perturbations of depth (d0 is over-fitted on train).

Gate (val; fail -> E1 is INVALID and nothing is concluded about the idea): (a) reference reproduced within
0.001 m; (b) S on ground-truth depth explains >= 0.30 of the per-bin variance of E around the train-mean
envelope; (c) the misfit of the right depth map is lower than that of another position of the same scene
for >= 90 % of images.

Reading (test, image bootstrap, per scene):
- **R1 gain**: corrected better than d0 by > 0.014 m, CI lower end > 0.010 m, all three scenes
  agree -> next step is to use the misfit in training (reported, own registration).
- **R2 unused information**: R1 not met, but corrected better than d0 AND better than E-shuf, both with CI
  lower end > 0 and all three scenes -> the echo holds information the reference leaves unused, too little
  to claim a gain; one follow-up may be registered.
- Neither -> this form (test-time correction by a learned echo forward model) is closed.
- S-dirshuf and C-gen are reported with the same rule; if C-gen is at least as good as the correction, the
  physical forward model is not the reason for any gain.
Descriptive (val): share of images with misfit(GT) < misfit(d0), with the real and the shuffled echo; cosine
between the first correction step and log(GT / d0) on the 8 x 16 grid.

Limits written now: one seed, one simulated data set; the four headings are separate renders, so E carries
render noise; about 4 independent directional measurements per bin leave many depth maps with the same echo;
reflectance and range can trade off; C-gen trains on synthetic perturbations, not on real test errors.

## Amendment 1 (12-15 15:17 KST, Mac date output; before any E1 number was produced or seen)
Implementation written by Codex on CPU, reviewed by this session. Fixed before the run:
- Range = stored z-depth / max|ray component|.
- Delay origin = sample 49 (direct peak: 36 of 48 train ear signals at 49, 12 at 47). On six train positions the
  first reflection onset is within 17 samples (6 cm of range) of origin + 2 x range / c (threshold proxy).
- Energy per ray uses r^-2, not r^-4: the rays are weighted by solid angle and the patch behind a ray grows as r^2.
- Late reflections: causal dilated convolution along delay (kernel 5, dilations 1 to 16), so a late bin can depend
  on arrivals up to about 15 m earlier; the first draft reached only about 1.4 m.
- C-gen reads the echo at full delay resolution (first draft averaged it to 16 bins, a weak control).
- Invalid pixels of the val ground truth in gates (b), (c) and the descriptive items are filled with d0, as in
  training. They enter no correction and no score.
- The misfit is the Gaussian negative log likelihood with the predicted variance, averaged over bins.
- Parameters: S 69,252, S-dirshuf 69,252, C-gen 71,353 (+3.0 %). Adam 0.002, batch 32, 16 epochs for all
  three. Correction: Adam 0.02, 60 steps. C-gen perturbations: std 0.10 in log depth on the 8 x 16 grid.
- lambda scale: the value at which the L2 gradient at delta RMS 0.10 equals the RMS echo gradient on train.
- The first Adam step is sign-like, so the cosine item describes signs only.
- Hard stop at 30 minutes of card time; a stopped chain is reported as not finished, not as a result.

## E1 result (seed 0, recorded 12-15 15:31 KST, Mac date output)
Chain 642 s of card time (0.18 GPU-h). Files `results/e1_scores.json`, `e1_gates.json`, `timing.json`.
Gates passed: (a) val 0.265194 m reproduced; (b) explained variance 0.462 (>= 0.30); (c) right position
preferred in 97.9 % (>= 90 %).

| test MAE (m) | all | apartment_2 | frl_apartment_5 | office_4 | gain over d0 (CI) |
|---|---|---|---|---|---|
| d0 (reference) | 0.23774 | 0.27975 | 0.24567 | 0.18780 | |
| corrected | 0.23765 | 0.27987 | 0.24549 | 0.18758 | +0.0001 (-0.0001..0.0002) |
| E-shuf (echo of another position) | 0.23914 | 0.28042 | 0.24895 | 0.18805 | -0.0014 (-0.0017..-0.0011) |
| S-dirshuf (permuted directions) | 0.23762 | 0.27978 | 0.24547 | 0.18761 | +0.0001 (-0.0000..0.0002) |
| C-gen (generic corrector) | 0.23863 | 0.28060 | 0.24576 | 0.18955 | -0.0009 (-0.0010..-0.0008) |

- **R1 not met, R2 not met -> CLOSED by the registered rule.** The correction changes nothing (+0.0001 m).
- Val chose the largest lambda (val MAE 0.2791 / 0.2670 / 0.2649 for 0.1 / 1 / 10 x scale; d0 0.2652): the less the
  echo was allowed to move the depth, the better. The choice sits at the edge of the grid.
- The measured echo beats the echo of another position by 0.0015 m (CI 0.0012..0.0018, three scenes), so the misfit
  is not empty, but it does not improve d0.
- Val description: the misfit prefers the true depth to d0 in 92 % of images (70 % with a shuffled echo, so much of
  this preference does not come from the matching echo). First-step cosine with the true correction: 0.08.

### Defect found after scoring (train scenes only; no val / test number used)
S and S-dirshuf fit equally well (train loss 0.570 / 0.570), which should not happen. Checks, CPU:
- `diag_ild_linear.py`: a linear fit from the depth map seen through the PHYSICAL headings predicts the interaural
  level difference on two held-out train scenes with correlation 0.88-0.92 (0.5-1.3 m), 0.59-0.78 (1.3-2.0 m),
  0.20-0.40 beyond. With the model's label headings: 0.03-0.05 at 0.5-1.3 m. The directional signal is there and the
  heading convention is right.
- S as trained predicts that difference with correlation about 0, even on its own train data (predicted spread
  0.02-0.07 against 0.23-0.85 measured).
- Cause: the delay network mixes all 32 ear-band channels and has no path from a channel's own arrivals to its own
  output, so it settles on the part common to all channels. `diag_forward_direction.py`: sharing that
  network across the 8 channels with a direct path gives correlation 0.84-0.89 (0.5-1.3 m) and 0.68-0.73 (1.3-2.0 m)
  after 100-600 steps; the version as run stays within -0.13..0.17 there. Overall fit is similar (held-out NLL after 600 steps
  0.691 shared, 0.662 as run; after 300 steps 0.653 / 0.666), which is why gates (b) and (c) did not catch it.
- The gates tested position and delay only. A direction gate was missing from the registration: our omission.

What E1 supports: a correction driven by delay without direction does not improve the reference. What it does not
support: any statement on direction-resolved echo fitting (part B).

Proposal, NOT run (needs a decision, since the form is closed by its rule): E1b = the same test with the channel-shared
delay network, one added gate (interaural level correlation on held-out train scenes >= 0.6 at 0.5-2 m, and S clearly
above S-dirshuf), larger lambda values added to the grid, all R1 / R2 thresholds unchanged, about 0.1-0.2 GPU-h with the cached
predictions. The test split has been scored once for this idea; E1b would be its second look.
