# Related work for the range-support prior (geoprior D, V3)

Checked 2026-12-08. Venues are given only where the read source states them. Tags: **[body read]** = method and experiment sections read in the PDF/full text
(not every page); **[code read]** = the named file was opened; **[abstract only]** = nothing beyond
abstract/introduction was read. "Ours" = stage 1 decodes depth from corrupted direction-wise range
histograms `q` (depth maps only); stage 2 learns echo -> `q` with the decoder frozen.

## A. Range histogram + learned prior (closest structure)

**1. Nishimura, Lindell, Metzler, Wetzstein. "Disambiguating Monocular Depth Estimation with a Single Transient." ECCV 2020.** [PDF](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123660137.pdf) **[body read] [code read]**
- Code: [single_spad_depth](https://github.com/computational-imaging/single_spad_depth), `models/mde_transient.py`: `MDETransient.find_movement` / `move_pixels`, `TransientPreprocessor`; oracle baselines `models/mde_gt_hist.py`, `mde_median.py`.
- Mechanism: one diffused SPAD pixel measures `s(t) = ∬ α(x,y)/z² · g(t − 2z/c)` (Eq. 1). After ambient removal, `z²` falloff correction and log-spaced re-binning, the monocular depth map's reflectance-weighted histogram is matched exactly to the transient (movement matrix `T`, Morovic et al.).
- Borrow: the oracle ladder (raw, median-scaled, GT-histogram-matched, measured-histogram-matched) and the falloff/reflectance weighting that separates a measured profile from a pixel-count histogram.
- Differs: their prior is an RGB network giving per-pixel ordering; the histogram only remaps values. We have no image, so our decoder must also supply the arrangement.

**2. Jungerman, Ingle, Li, Gupta. "3D Scene Inference from Transient Histograms." ECCV 2022.** [arXiv 2211.05094](https://arxiv.org/abs/2211.05094) **[body read]**
- Code: none linked in the paper text.
- Mechanism: one transient recovers a plane's distance and tilt but not the normal's azimuth ("rotational symmetry"). A 4×3 (25° FoV each) or 20×15 (10°) grid of transients, reduced to the `k` = 4 / 16 lowest Fourier coefficients, is decoded to 640×480 depth by a CNN; RGB refinement optional.
- Borrow: this already is "grid of direction-wise range histograms -> dense depth, no image". Use its baseline (per-cell peak + bilinear upsampling) and report our ceiling at comparably coarse grids.
- Differs: their histograms are measured per zone; ours must be inferred from echoes that resolve direction only at hemisphere scale, and the decoder is trained before any measurement exists.

**3. Li et al. "DELTAR: Depth Estimation from a Light-weight ToF Sensor and RGB Image." ECCV 2022.** [arXiv 2209.13362](https://arxiv.org/abs/2209.13362) **[body read] [code read]**
- Code: [zju3dv/deltar](https://github.com/zju3dv/deltar), `src/utils/dataloader.py`: `get_hist_parallel` (zone histograms simulated from depth), `sample_point_from_hist_parallel`; zone dropout and mean noise in `src/dataloader/nyu.py`.
- Mechanism: 8×8 zones each return a depth distribution (Gaussian mean/variance); depth hypotheses are sampled uniformly on its inverse CDF, encoded by PointNet and fused with RGB by attention. Direct mean/variance encoding worked worse.
- Borrow: quantile (inverse-CDF) encoding of `q` as an alternative to a K-bin histogram; training on distributions simulated from depth, with zone dropout, as precedent for our corruption model.
- Differs: RGB is required and zones are sharp; no angular blur or leak.

## B. What echoes identify

**4. Dokmanić, Parhizkar, Walther, Lu, Vetterli. "Acoustic echoes reveal room shape." PNAS 2013.** [doi:10.1073/pnas.1221464110](https://doi.org/10.1073/pnas.1221464110) (open access, PMC3725100) **[body read]**
- Code: none found.
- Mechanism: candidate echo delays are assigned to walls by testing whether the microphone Euclidean distance matrix, augmented with one image source, keeps rank ≤ 5. Theorem 1: unlabeled first-order echoes specify a convex polyhedral room with probability 1; four microphones is the minimum in 3D without higher-order echoes.
- Borrow: the statement of what is identifiable, and that higher-order echoes are "delicate to use" — support for modelling them as false range modes.
- Differs: needs arrival times at ≥ 4 separated microphones and convex planar rooms. We have magnitude spectrograms from binaural headings at one position; no identifiability result transfers.

## C. Echo / audio depth

**5. Ismail, Malik, Ong. "V2E-CCL." CVPR 2026 Findings.** [CVF PDF](https://openaccess.thecvf.com/content/CVPR2026F/papers/Ismail_Visual2Echo_Compositional_Contrastive_Learning_V2E-CCL_Binaural_Knowledge_Distilled_Network_for_CVPRF_2026_paper.pdf) **[body read]**
- Code: [repository](https://github.com/ailabspace/Visual2Echo-Compositional-Contrastive-Learning-for-Depth-Prediction) (file list seen, not read).
- Mechanism: a frozen RGB depth teacher is distilled into an echo student by contrastive latent alignment; audio-only inference, 128×128, Replica/Matterport3D.
- Borrow: mandatory baseline for "prior from another source".
- Differs: its prior needs RGB paired with echo; ours needs depth maps only.

**6. Yun, Na, Kim. "Dense 2D-3D Indoor Prediction with Sound via Aligned Cross-Modal Distillation." 2023.** [arXiv 2309.11081](https://arxiv.org/abs/2309.11081) **[body read]**
- Code: [hs-yn/DAPS](https://github.com/hs-yn/DAPS) (not read).
- Mechanism: vision-to-audio distillation with learnable spatial embeddings (SAM); binaural STFT input, equirectangular targets. States it is first on omnidirectional dense prediction from audio.
- Differs: same dependence on paired vision.

**7. Parida et al. "Beyond Image to Depth: Improving Depth Prediction using Echoes." 2021.** [arXiv 2103.08468](https://arxiv.org/abs/2103.08468) **[body read]**
- Code: [project page](https://krantiparida.github.io/projects/bimgdepth.html) (not read).
- Mechanism: echo model `y(t) = x(t) + Σ aᵢ x(t − tᵢ)`, `tᵢ = 2dᵢ/vₛ`, amplitudes set by material (Eq. 1) — the acoustic form of entry 1's Eq. 1. Fuses RGB + echo with material-aware attention.
- Differs: RGB at inference.

**8. Christensen, Hornauer, Yu. "BatVision." ICRA 2020.** [arXiv 1912.07011](https://arxiv.org/abs/1912.07011) **[body read]**
- Code: [SaschaHornauer/Batvision](https://github.com/SaschaHornauer/Batvision), link from the paper (not read).
- Mechanism: binaural waveform/spectrogram -> 1024-d vector -> upsampling generator with patch discriminator, 128×128. No separately learned prior.

**9. Zhang et al. "EchoDiffusion." AAAI 2025.** [doi:10.1609/aaai.v39i21.34416](https://doi.org/10.1609/aaai.v39i21.34416) **[body read] [code read]** (publisher blocks scripted access; PDF read from an archived copy)
- Code: [wjzhang-ai/EchoDiffusion](https://github.com/wjzhang-ai/EchoDiffusion), `models/ecoNet.py`.
- Mechanism: spectrogram -> latent (MALF-Net); frozen-feature-extractor Wav2Vec waveform embedding conditions an SD-style UNet; a regressor decodes UNet features to depth. In the released code the UNet is called once at a fixed timestep (`t = torch.ones(...)`), not sampled iteratively.
- Differs: trained end-to-end on pairs; no depth-only prior.

## D. Priors and range evidence in other modalities

**10. Zhao, Chiou, Garg. "GRADE." MobiCom 2026.** [arXiv 2609.10756](https://arxiv.org/abs/2609.10756) **[body read]**
- Code: [project page](https://phi-lab-rice.github.io/GRADE) (not read).
- Mechanism: radar spectra -> coarse metric depth -> latent diffusion refinement. Table 4: refinement without visual guidance worsens MAE (0.320 -> 0.360 m); "a pretrained diffusion prior therefore does not improve the radar estimate by itself."
- Borrow: the objection our shuffled-pair and no-prior arms must answer.

**11. Viola et al. "Marigold-DC: Zero-Shot Monocular Depth Completion with Guided Diffusion." 2024.** [arXiv 2412.13389](https://arxiv.org/abs/2412.13389) **[body read] [code read]**
- Code: [prs-eth/Marigold-DC](https://github.com/prs-eth/Marigold-DC), `marigold_dc.py` (`MarigoldDepthCompletionPipeline.__call__`).
- Mechanism: at each denoising step the Tweedie preview is decoded, mapped to metric by learnable scale/shift, and an L1+L2 loss on sparse depth is backpropagated into the latent.
- Differs: per-pixel sparse depth and an RGB-conditioned prior.

**12. Tan et al. "Masked Depth Modeling for Spatial Perception" (LingBot-Depth).** [arXiv 2601.17895](https://arxiv.org/abs/2601.17895) **[body read]**
- Code: [robbyant/lingbot-depth](https://github.com/robbyant/lingbot-depth); `mdm/model/dinov2_rgbd/models/mask_utils.py` located, not read.
- Mechanism: sensor-invalid depth is treated as masked tokens and reconstructed with full RGB as condition.
- Differs: RGB-conditioned; evidence is missing, not blurred in angle.

**13. Chung et al. "Diffusion Posterior Sampling." ICLR 2023.** [arXiv 2209.14687](https://arxiv.org/abs/2209.14687) **[body read] [code read]**
- Code: [DPS2022/diffusion-posterior-sampling](https://github.com/DPS2022/diffusion-posterior-sampling), `guided_diffusion/condition_methods.py`: `PosteriorSampling.conditioning`, `grad_and_value`.
- Mechanism: `x_{i−1} ← x'_{i−1} − ζ ∇_{x_i} ‖y − A(x̂₀)‖` (Alg. 1); prior trained without measurements, known forward operator `A`.
- Borrow: same separation as ours. `A` = "depth -> range support" is known in our case, so measurement consistency `‖q − A(depth_out)‖` is computable.
- Differs: we amortise in one decoder pass and get a point estimate, not posterior samples.

**Abstract only, not used for design:** RadarHD ([arXiv 2206.09273](https://arxiv.org/abs/2206.09273)); XD-RCDepth ([arXiv 2510.13565](https://arxiv.org/abs/2510.13565)); Wang et al., sonar pseudo front depth ([arXiv 2208.00233](https://arxiv.org/abs/2208.00233)); Mu et al., low-cost single-photon cameras ([arXiv 2403.17801](https://arxiv.org/abs/2403.17801)). Not opened: classical plug-and-play priors, seismic inversion, AdaBins.

## Design changes these sources suggest

- Add entry 1 as a baseline: histogram-match each audio baseline's output to (a) the GT global depth histogram (oracle) and (b) an echo-predicted global range profile. If (a) matches our method, direction-wise `q` adds nothing.
- Report the stage-1 ceiling on coarse grids (1×2, 2×4, 4×3-like) with entry 2's peak + upsampling baseline, since the echo resolves about a hemisphere.
- `depth_to_support` counts pixels; measured profiles are weighted by reflectance and range falloff (entries 1, 2, 7). Add random per-bin gain / falloff to the corruption model, and weight the leak's direction average by solid angle (it is currently an unweighted mean over the ERP grid).
- Add spurious far-range modes for higher-order echoes (entry 4), not only blur and leak.
- Try inverse-CDF quantile encoding of `q` (entry 3).
- Log `‖q − A(depth_out)‖` as a consistency diagnostic (entry 13); run a vision-distilled student (entries 5, 6) at the same pair budget.

## Claims we must not make

- First omnidirectional audio-only depth (entry 6), or first to decode depth from range histograms with a learned prior (entries 1-3).
- That echoes identify per-direction range: the only guarantee found (entry 4) needs timing at four separated microphones in convex rooms.
- That a prior helps by itself (entry 10) before the shuffled-pair and no-prior arms separate.
- "Posterior", "uncertainty" or "diffusion" language: the decoder is a deterministic point estimator.
- "No paired data": stage 2 uses audio-depth pairs.
- Generality beyond the simulated indoor datasets tested.
