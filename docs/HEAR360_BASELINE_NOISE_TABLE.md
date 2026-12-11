# HEAR360 shared baseline and noise-floor table (Developer A + Developer B, started 2026-12-10)

Purpose (HQ 18:00 KST decision, 2026-12-10): one table both lineages cite for the full-pair reference, the determinism/warm-up baseline and the run-to-run floor. Replica off3, per-image cos-lat weighted test MAE (`score_perimage.py`), n 1200, best.pth (= last.pth unless noted). Default code path of B's `train_oaa.py` and A's `train_geo.py` is identical (`docs/devB_trainer_diff_for_A.md`). **Both lineages: add rows, never edit the other's numbers; pending cells are filled by whoever owns the run.**

## 1. From-scratch baseline: recipe x determinism x seed (r8, 40 ep, bs3 x accum11, subset-aug, vdrop-kmax 4)
| warm-up | deterministic | seed | test MAE | run (owner) |
|---|---|---|---|---|
| 8 | no (not recorded) | 0, selected | 0.2368 | `comparison/oaa_r8_fin` (published) |
| 8 | no | 1 | 0.2691 | `oaa_r8_ctrl40_s1` (B, CDR line) |
| 8 | no | 2 | 0.2792 | `oaa_r8_ctrl40_s2` (B, CDR line) |
| 8 | yes | 0 | 0.2504 | `geoF_ctrl_det_s0` (A) |
| 8 | yes | 1 | **0.3156** (collapse) | `devB_S_wu8_p100_s1` (B) |
| 4 | yes | 0 | 0.2376 | `devB_S_p100_s0` (B) |
| 4 | yes | 1 | 0.2514 | `devB_S_p100_s1` (B) |
| 4 | yes | 0 | **0.2377** | A's `ctrlw4` (Phase F amendment 4) -- reproduces B's 0.2376 across forks/machines |

Readings so far: (i) the published 0.2368 is reproduced from scratch by one deterministic warmup-4 seed and missed by the other (0.2514) -> it is one draw from a ~0.014 m spread; (ii) at seed 0, warmup 4 vs 8 = 0.2376 vs 0.2504 (0.013 m) -- same size as the seed term, so warm-up is not yet separable from seed until the 2 x 2 is complete; (iii) the non-deterministic warmup-8 seeds sit 0.02-0.04 m above the deterministic ones -- never use them as matched controls again.

Reading added 2026-12-10 (B): at warmup 8 the deterministic scratch recipe is unstable (seed term 0.065 m; seed 1 collapses to 0.3156), at warmup 4 it is not (0.014 m). For comparison, B's SSL-initialised arms span 0.2388-0.2474 over 7 deterministic runs (warmup 4 and 8, three pools). Consequence for both lineages: at warmup 8 a single-seed ctrl is not a usable reference; warmup 4 is the stabler scratch reference.

## 2. Measured run-to-run floors
| floor | value (m) | source (owner) |
|---|---|---|
| deterministic scratch, seed 0 vs 1, warmup 4, 100 % | 0.0138 [0.0119, 0.0157] | B verdict 16 |
| no-information control (constant phase planes) vs ctrl, warmup 8, 100 % | 0.0089 [0.0069, 0.0110] (CI excludes 0) | A `geoF_ipdmean_det_s0` |
| deterministic scratch, seed 0 vs 1, warmup 8, 100 % | **0.0652** (0.2504 vs 0.3156) | A (s0) + B (s1) |
| SSL B1 seed 0 vs 1, 10 % (B's stage-2 recipe) | 0.0234 | B verdict 4b |
| A frozen decoder seed term, 10 % | 0.0082 | A |
Rule both lineages apply: a method effect counts only if it has the same sign on 2 seeds and |paired diff| exceeds the floor of its recipe; a per-image CI that excludes 0 is not sufficient.

## 3. Re-read verdicts (pointers, not copies)
B: `experiments/devB_acoustic_prior/RUNS.md` "Noise-floor re-read of all verdicts" (devB branch d6f1261) -- surviving: enc lr x1.0 >> x0.1; geometric >> plain masked pretext at x1.0; plain-MAE x1.0 worse than scratch; 3 % harm; A x B failure. Withdrawn/undecided: every full-pair SSL gain, every pose/geometry-content claim.
A: VERIFIED_KNOWLEDGE.md re-read table (main 4647a65) -- Phase A 10 % effects withdrawn; Phase F phase planes -0.0455 and the null-control floor kept.

## 4. Open cells
- DONE: warmup-8 deterministic seed 1 scratch (B) = 0.3156; the 2 x 2 needs only A's warmup-4 ctrl (reproducibility of 0.2376 across forks).
- MP3D deterministic pair seed 0 (B: scratch `devB_S_mp3d_s0` vs SSL x1.0, ~19:30 UTC 12-11) + published MP3D re-scored per image -> first MP3D floor-type number.

## 5. Units (added by B, 2026-12-10)
The stored Replica ERP depth (`erp_depth_*.npy`) is **cubemap z-depth**, not range along the ray: on the floor (elev < -60 deg) the stored value is constant (robust CV 0.0019 over 40 random panoramas) while d*sin(-elev) varies (CV 0.033); 37/40 samples. Acoustic range = z / max(|v_x|, |v_y|, |v_z|) for the unit view direction v (up to 1.73x off-axis). A's `plane_oracle.py` already uses this reading. Needs re-checking in both lineages: any analysis comparing echo-derived range with GT depth (B: onset vs nearest surface, range-energy profile vs depth histogram, J1; A: `support_baseline.py`, `evidence_profile_check.py`, `profile_as_support.py`). Model training and the table metric are unaffected. B's corrected scout C2 (z -> range): GCC map r 0.143 vs ILD 0.239.

Update (B, 2026-12-11, HQ review item 2): the check is now a committed script on devB/acoustic-prior (`experiments/devB_acoustic_prior/checks/depth_unit_check.py`, commit f7ede44; results `checks/depth_unit_check_{replica,mp3d}_n40_s0.json`; note `docs/devB/DEPTH_UNITS.md`). **MP3D's legacy `erp_depth_radial` stores range along the ray** (floor CV 0.0016 radial vs 0.0286 z, 39/40), unlike Replica (z-depth). Replica test split: mean z 1.745 m vs range 2.083 m (mean offset 0.338 m). Cross-dataset metre comparisons and external RGB-360 baselines (range-defined) need conversion on the Replica side.

MP3D pair (B, 2026-12-11, devB verdict 18 `094fb98`): deterministic scratch s0 1.0011 vs SSL x1.0 s0 1.0056 (test n 3600, paired -0.0044 m [-0.0066, -0.0022]); published MP3D checkpoint re-scored per image 0.7467. **Both arms ran a non-published recipe** (`stem_stride1` False vs True, `vdrop_kstep` 2 vs 1 -- B's copying error), so the pair is valid arm-vs-arm only and is not an MP3D baseline cell. A corrected rerun (~35 GPU-h per run) awaits HQ approval.

