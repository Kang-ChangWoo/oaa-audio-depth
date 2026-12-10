# NEXT_CONTRIBUTION_SCOUT — HEAR360, Developer B (HQ request 2026-12-10)

Constraints from HQ: no low-data detour; full pairs; harness shared with A (deterministic, run-to-run floor 0.014 m, 2 seeds, same sign on both). Target error (A's diagnosis): placement of ranges at 11-90 deg, not range values or scale.

## 0. Rig facts (verified on the data, not assumed)
- 8 channels = 4 separate renders at the same position, head yaw 0/90/180/270, binaural (HRTF) ears.
- The **emitter is fixed in the world** while the head rotates: direct-path ITD 0 / -7 / 0 / +7 samples and ILD 0 / -18.5 / 0 / +18.5 dB at yaw 0/90/180/270 (room_2 steps 0-3). The direct spike sits at sample 49 (~0.35 m source-receiver distance).
- Interaural lag range is only about +-7 samples at 48 kHz, so time-difference lateral resolution is coarse (one sample ~ 8 deg near the median plane, much worse toward the sides).
- **The stored ERP depth is cubemap z-depth, not range along the ray** (floor test on 40 random panoramas, |elev| > 60 deg: stored value constant, robust CV 0.0019, vs implied height from the range reading CV 0.033; 37/40 samples). Acoustic range = z / max(|v_x|, |v_y|, |v_z|), up to 1.73x larger off-axis. Every range-vs-depth comparison must convert.
- The data index already contains the C4 structure: the 4 samples of a position are the same 8 recordings in cyclic order with 90-deg-rolled depth panoramas (any step can be the "front").

## 1. Q1 — spherical / circular harmonics on this rig
- Ear axes sample only four world azimuths {0, 90, 180, 270}, each twice (left ear of yaw k and right ear of yaw k+2, mirrored HRTF). That supports **circular** harmonics of order 0 and 1 and only the cos(2 phi) part of order 2 (sin(2 phi) is aliased). There is **no elevation sampling** (all headings horizontal), so no vertical (Z / order-1 m=0) component: true first-order Ambisonics (W, X, Y, Z) cannot be formed; a horizontal-only, energy-based W/X/Y is possible.
- Phase-coherent B-format would additionally need HRTF-aware binaural-to-ambisonic encoding (frequency-dependent); the 4 headings are separate renders, coherent in simulation only.
- **Rotation-equivariant representation: yes, for C4** (the 90-deg yaw group acts on the 8 channels by a fixed permutation and on the panorama by a 128-px roll). Full SO(2)/SO(3) equivariance is not identifiable with 4 headings.

## 2. Q2 — can SH / Ambisonics target the 11-90 deg placement error?
- Order-1 beams are ~90 deg or wider, so a harmonic representation of this rig is hemisphere-scale by construction; it cannot by itself resolve 11-45 deg.
- A parametric per-time-window DOA (DirAC-like) could in principle be sharper than the beam. **Checked (C2 below): it is not, on this rig** — an analytic GCC-PHAT range x azimuth map gives azimuth-peak errors of ~77 deg (chance 90) and a weaker correlation with the GT than the plain ILD cue (0.14 vs 0.24; ILD peak error 62 deg).
- Conclusion for Q1/Q2: SH/Ambisonics on the existing binaural rig does not give a new fine-direction cue; it would need a different sensor (true FOA/HOA microphone, i.e. a re-rendered dataset), which changes the benchmark rig.

## 3. Candidates
| id | candidate | closest prior work (scan 2026-12-10, see section 4) | cheapest check | result / status | GPU-h if pursued |
|---|---|---|---|---|---|
| C1 | **C4-equivariant echo encoder/decoder** (weights tied across the 90-deg heading group; prediction exactly rolls with yaw) | Sato et al. TASLP 2021 (SO(3) ambisonic DNNs), icoCNN (Diaz-Guerra TASLP 2023), EquiSELD 2026 — none for echo depth; no work exploits the heading group of rotated binaural captures | eval-only C4 test-time averaging on the deterministic scratch checkpoints: does forcing equivariance at test time gain >= 0.014 m on both seeds? (`scout_c4_tta.py`, CPU) | **closed**: C4 test-time averaging gains only 0.0013 m [0.0009, 0.0016] (s0) and 0.0030 m [0.0024, 0.0035] (s1), 10x below the 0.014 m floor, although the models are not exactly equivariant (rolled-prediction disagreement 0.025 / 0.039 m); GT roll check exact (6e-6 m) | — |
| C2 | analytic GCC-PHAT / SRP range x azimuth map as input | BatVision-GCC-PHAT (arXiv 2006.07995), **SAGENet (IROS 2025, code)** adds signal-processing geometric cues to binaural echo depth; Steckel eRTIS range-azimuth "energyscapes" (dense arrays) | `scout_gcc_range_azimuth.py` (CPU, 160 train groups for calibration, 300 val groups) | **not supported** (corrected GT unit, z-depth -> range): r = +0.143 [+0.128, +0.159] vs ILD-only **+0.239** [+0.226, +0.253], shuffled +0.008; azimuth-peak error 77 deg vs ILD 62 deg (chance 90); |elev| < 30 deg band: 0.123 vs 0.216. The analytic time-difference map is weaker than the level cue the network already receives. (First run binned the stored z-depth as range and underestimated both: 0.056 / 0.052.) | — |
| C3 | image-source / first-order reflection assignment decoder | Dokmanic PNAS 2013, EchoSLAM 2016, EchoScan TASLP 2024, reflector localisation (2402.06246, 2409.12094) — all output room/plane parameters, none a dense echo-depth panorama | A has registered H-c (plane-assignment decoder with an oracle bound) | **owned by A**; B supports (no duplicate run) | A's estimate |
| C4 | microphone-count / layout-invariant learning | GI-DOAEnet 2025, PhaseCoder 2601.21124, Geo-DConv 2607.18658, array-transfer-function conditioning 2608.09425 | existing numbers: r2 0.2894 / fb 0.2596 / r6 0.2384 / r8 0.2368 (`comparison/compare.json`) — accuracy saturates at 6 views; OAA already takes 2-8 observations with view dropout | not an accuracy lever at full data (a deployment property); not pursued | — |
| C5 | true first-order Ambisonics sensor (re-rendered FOA RIRs) as an upper bound | Poschadel et al. AES 2021 (HOA room geometry), Zhu-Rahtu-Zhao 2207.01136 renders ambisonic RIRs then converts to binaural | would need a new render of Replica with an FOA receiver | changes the benchmark rig; only as an upper-bound study with HQ approval | render cost + ~15 |

## 4. Positioning against the direct echo-depth baselines (from the scan; unverified items marked there)
- Zhu, Rahtu & Zhao, "Beyond Visual Field of View" (arXiv 2207.01136): **already uses 4 binaural orientations (0/90/180/270) on Replica/MP3D** with a per-orientation encoder and concatenation — our rig is not new; any contribution must be in how the headings are combined.
- SAGENet (IROS 2025, code github.com/zjuersdsd/SAGENet): binaural echo depth plus signal-processing geometric cues and reflection-attending queries — the closest competitor to C2 and a required comparison for any cue-based method.
- VisualEchoes (ECCV 2020), Beyond Image to Depth (CVPR 2021), BatVision V1/V2, EchoDiffusion (AAAI 2025), PANO-ECHO (IEEE CAI 2024): magnitude-spectrogram inputs; none heading-equivariant; none reports direction-placement error separately.
- Gap that remains after the checks: reporting placement vs range error (A's decomposition) and a determinism/noise-floor protocol as an evaluation contribution; exploiting the C4 heading group (C1) was the other open gap but its upper bound is below the floor (section 5).

## 5. Recommendation (final, 2026-12-10)
- C2: closed (CPU evidence + prior work).
- C3: A's line; B contributes analysis/support.
- C4: closed (saturation at 6 views).
- C1: closed by its registered check (an exact-equivariance upper bound via test-time averaging moves MAE by 0.001-0.003 m, far below the floor; enforcing equivariance in the architecture cannot be expected to do more at full pairs, where the data already carry the C4 structure).
- **Net: no B-owned candidate passes its cheapest check.** No ANALYTIC fine-direction cue was found at this rig (C2) -- this is not evidence that no cue exists; a learned reader may still extract more (A's H-d probe), harmonic representations are hemisphere-scale by construction (Q1/Q2), and rotation structure is already exploited (C1). The remaining live hypotheses are A's (C3 plane-assignment decoder with oracle bound; Phase F input forms) and a sensor change (C5, needs HQ). B's proposed role: analysis/evaluation contribution (placement-vs-range decomposition and the determinism/floor protocol as an evaluation standard for echo depth, with the verified negative results on pretraining, analytic direction maps and equivariance) plus support runs for A on request. No GPU run requested.
