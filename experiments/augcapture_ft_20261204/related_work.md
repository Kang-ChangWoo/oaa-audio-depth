# Related work scan (2026-12-05, web scan by a literature subagent; items marked * were not re-opened from a canonical PDF)

Purpose: position the capture-defect randomisation (CDR) line. Verdict of the scan: no paper found that randomises the
three capture defects of a sweep-excited binaural echo-depth pipeline (excitation smearing, elevated non-decaying floor,
reverberation-tail excess) for sim-to-real transfer; the honest framing is "first to diagnose and fix these specific
defects for echo depth", not "first to use domain randomisation in acoustics".

## A. Echo / audio-visual depth, sim-to-real
- Parida et al., Beyond Image to Depth, CVPR 2021 (arXiv 2103.08468): RGB+echo depth on Replica/MP3D renders; no real-capture defect handling.
- Christensen et al., BatVision, ICRA 2020 (arXiv 1912.07011): real binaural data, no defect modelling or augmentation.
- Dejonghe et al., Audio-Visual BatVision Dataset, 2023 (arXiv 2303.07257): reports sim-to-real degradation, no fix.
- V2E-CCL, "Sim2Real evaluation of Visual-to-Echo Distillation for Binaural Depth", ICML 2026 listing*: representation alignment (vision to echo), not waveform-level defect randomisation.
- Honma et al., depth from ultrasonic echoes, 2024 (arXiv 2409.03336)*: names noise/attenuation sensitivity as open.
- Few-Shot Calibration for Sim-to-Real Speaker Distance Estimation, 2026 (arXiv 2609.29203): closes the gap with few-shot real fine-tuning -- the alternative strategy we do not need (no real data required beyond defect statistics).
- EchoScan (arXiv 2310.11728): classical TOA room reconstruction on sim+real RIRs, not a learned-robustness study.

## B. Sensor-defect / capture randomisation elsewhere
- Device-robust acoustic scene classification via impulse-response augmentation, 2023 (arXiv 2305.07499): randomise the capture channel, classification.
- RIR + noise augmentation for reverberation-robust ASR (Ko et al. 2017)*; SpecAugment (Park et al. 2019)*: corrupt-and-recover augmentation, spectrogram level.
- LiDAR range-noise/dropout randomisation (survey-level)*; calibrated domain randomisation for FMCW radar occupancy, 2026 (arXiv 2601.17871): aligns the simulated noise floor with the real one before randomising -- closest analogue to our floor term.
- What we can claim: the defect decomposition (three physically defined axes), the acceptance checker that turns them into capture requirements, and the measured robustness-vs-clean trade-off for depth regression. What we cannot claim: domain randomisation of capture defects as such.

## C. Consistency under augmentation
- AugMix (ICLR 2020, arXiv 1912.02781): JS consistency between clean and augmented predictions (classification).
- FixMatch (NeurIPS 2020, arXiv 2001.07685), Noisy Student (CVPR 2020, arXiv 1911.04252): weak/clean prediction as target for the strongly augmented view.
- EC-Depth (arXiv 2310.08044), ADAADepth (arXiv 2103.00853): clean-vs-augmented consistency for self-supervised monocular depth.
- RoboDepth challenge, 2023 (arXiv 2307.15061): robustness-under-corruption vs clean-accuracy trade-off benchmark framing.
- What we can claim for cycle 19: adapting a known recipe (clean-anchored consistency with GT retained) to cancel the clean cost of defect randomisation in supervised echo-depth regression; the mechanism is not new.
