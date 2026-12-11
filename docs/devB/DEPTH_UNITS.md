# Depth units of the two datasets (HQ review item 2, 2026-12-11)

Reproduce (CPU, GT depth only, ~2 min each; `source env.local.sh` first):
```
python experiments/devB_acoustic_prior/checks/depth_unit_check.py --dataset replica --n 40 --seed 0 --out experiments/devB_acoustic_prior/checks/depth_unit_check_replica_n40_s0.json
python experiments/devB_acoustic_prior/checks/depth_unit_check.py --dataset mp3d    --n 40 --seed 0 --out experiments/devB_acoustic_prior/checks/depth_unit_check_mp3d_n40_s0.json
```
Tests: T1 floor flatness (elev < -60 deg; z reading -> stored value constant, radial reading -> d sin(-e) constant), T2 cube-face alignment, T3 inverse-range planarity of horizon patches (independent of the floor).

| dataset (files the loaders read) | T1 robust CV, z / radial reading | T1 panoramas flatter under z | T3 median rel. error radial / z / z rotated 45 deg | T3 panoramas won by z | verdict |
|---|---|---|---|---|---|
| Replica `erp_depth/` (`data_0422.py`) | **0.0019** / 0.0331 | 37 / 40 | 0.0307 / **0.0234** / 0.0294 | 32 / 40 | **cubemap z-depth**, faces aligned at azimuth multiples of 90 deg (T2 best at offset 0) |
| MP3D `erp_depth_radial/` (`data_mp3d.py`) | 0.0286 / **0.0016** | 1 / 40 | **0.0487** / 0.0508 / 0.0500 | 20 / 40 (tie) | **range along the ray (radial)** — T1 decisive, T3 uninformative on MP3D's noisier meshes |
Independent confirmation of the Replica result: Astra (Codex) inverse-range plane fits on 144 panoramas, 18/18 scenes (`experiments/devB_acoustic_prior/results/verify/astra_20261210_unit_and_v16v17.md`).

**Consequences**
- The two datasets in this repository use DIFFERENT depth quantities: Replica = z-depth, MP3D = range. Any table that puts Replica and MP3D metre errors side by side, or any analysis that treats them as the same quantity, must say so; within one dataset all methods are scored on the same stored GT, so method rankings are self-consistent.
- Size on the Replica test split (60 panoramas, cos-lat weighted, z <= 10 m): mean z 1.745 m vs mean range 2.083 m (ratio 1.19), mean |range - z| **0.338 m** — larger than the models' MAE (~0.24 m). No pixel with z <= 10 m has range > 10 m on this sample (HQ item 1 asks for the full-split fraction; owned by A).
- **RGB 360 depth baselines (one line):** our Replica metre MAEs are on z-depth while equirectangular RGB-depth benchmarks are normally defined on range, so a metre-level comparison with an external RGB 360 baseline on Replica is only valid after converting one side (range = z / max|v_i|, mean offset ~0.34 m on our test split); MP3D numbers are already on range.
