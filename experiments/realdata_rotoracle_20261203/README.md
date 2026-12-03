# Rotation-equivariance oracle on paired real captures (2026-12-03)

GT-free test of whether the paper checkpoints read scene geometry from real binaural echoes.
A physical 45-degree rig rotation must roll the predicted ERP by 64 px and change nothing else.

- Script: `rot_equiv.py` (reads `cw_realdata/results_main5/<scene>{,_45rotated}/pred_*.npy`, no inference).
- Data: 6 scene pairs from the 2026-11-04 binaural capture (3 positions in a small room, 3 in a U-shaped room),
  predictions by OAA-CNN / BatVision / EchoDiffusion (Replica and MP3D checkpoints) at 2/4/6/8 channels.
- Pre-registered criteria (written before the numbers): Go if OAA r8 reaches r_rot >= 0.6 and E = r_rot - r_null >= 0.2
  in >= 4/6 pairs with a consistent roll sign; Pivot if E < 0.1 for every model and mode.

## Result: Pivot (every model, every mode)

Mean over the 6 pairs, horizon profile, `none` variant (E = r at the correct 45-degree roll minus the best wrong roll;
r0 = no roll; r_prior = similarity to the leave-one-out mean of all captures; r_xscene = correct roll against a
*different* position's rotated capture, the negative control):

| ckpt | model | ch | r0 | r_rot | r_null | E | E(full map) | r_prior | r_xscene |
|---|---|---|---|---|---|---|---|---|---|
| Replica | OAA | 8 | 0.45 | 0.48 | 0.78 | -0.30 | -0.05 | 0.44 | 0.42 |
| Replica | OAA | 6 | 0.47 | 0.44 | 0.84 | -0.41 | -0.10 | 0.63 | 0.33 |
| Replica | OAA | 4 | -0.06 | 0.19 | 0.60 | -0.41 | -0.13 | 0.24 | 0.09 |
| Replica | OAA | 2 | 0.36 | 0.55 | 0.58 | -0.03 | -0.04 | 0.66 | 0.43 |
| MP3D | OAA | 8 | 0.26 | 0.52 | 0.56 | -0.03 | -0.05 | 0.19 | 0.39 |
| Replica | BatVision | 8 | 0.67 | 0.47 | 0.75 | -0.28 | -0.17 | 0.65 | 0.41 |
| MP3D | BatVision | 8 | 0.41 | 0.63 | 0.73 | -0.10 | -0.01 | 0.53 | 0.46 |
| Replica | EchoDiffusion | 8 | 0.54 | -0.15 | 0.67 | -0.82 | -0.12 | 0.70 | -0.19 |

Full table: `summary.tsv` / `rows.json` in the results directory (kept outside the repository).

1. The correct 45-degree roll never beats a wrong roll (E < 0 in all 40 model x mode x variant cells, both on the
   horizon and on the full map). The roll sign is not even consistent across the 6 pairs for most cells.
2. The correct pair is no more similar than a different position's rotated capture (r_rot ~ r_xscene), i.e. no
   scene specificity. Predictions correlate as much or more with the all-capture mean (r_prior 0.2-0.8).
3. Equivariance does not improve from 2 to 8 channels.

Falsified: "the paper checkpoints, zero-shot, read geometry from these real binaural echoes" -- at least in the sense
of producing a panorama that follows the physical rig. All earlier real-data verdicts that rested on inter-model
agreement or Replica/MP3D agreement are therefore not evidence of correct geometry.

Caveats carried forward: 6 pairs from 2 rooms; the rotated captures were taken as separate sessions (operator and
speaker placement may differ beyond the rotation); 16-px ray-lift quantisation was absorbed with +-8 px slack.

Next (pre-registered): sim-side oracle that injects the measured real-recording deviations into simulated test IRs
to bound how much each can cost, plus an interaural-cue ablation -- `experiments/simgap_oracle_20261203/`.
