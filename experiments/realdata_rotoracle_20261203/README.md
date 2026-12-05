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

## Addendum A: 13 pairs (three captures) -- same verdict

Adding the 2026-11-01 and 2026-11-03 captures (`results_main3`, `results_main4`: hall, two corner rooms, a big hall,
a small room; one pair is a 30-degree rotation, 43 px) gives 13 pairs. E stays negative in every cell
(OAA r8 Replica -0.31, MP3D -0.29; BatVision r8 Replica -0.48, MP3D -0.17; EchoDiffusion r8 -0.74) and the roll
sign is still inconsistent across pairs. Table: `all13/summary.tsv` in the results directory.

## Addendum B: reliability vs validity (test-retest on physically identical configurations)

`retest.py`: the base capture on its 45/135/225/315 ring (`--rot 45`) is the same physical configuration as the
rotated capture's 0/90/180/270 ring, recorded minutes apart. Horizon r at roll 0 (6 pairs, 2026-11-04 capture):

| ckpt / model | r(roll 0) | best other roll | argmax roll per pair |
|---|---|---|---|
| Replica / BatVision | **0.86** | 0.27 | 0,0,0,128,0,0 |
| Replica / OAA | 0.32 | 0.66 (+128) / 0.64 (+64) | 128,64,128,64,64,128 |
| MP3D / OAA | 0.40 | 0.21 | -64,0,0,192,0,64 |
| MP3D / BatVision | 0.29 | 0.37 (+128) | 0,0,128,0,256,128 |

- BatVision (Replica) is *reliable* -- re-recording the same configuration reproduces its panorama (r 0.86) -- yet
  it is not rotation-equivariant (E -0.28). Its output is therefore a deterministic function of the heading-slot
  assignment, i.e. anchored to the rig frame, not to the room. That is the behaviour of a model that reads the
  binaural signature of each slot rather than echo geometry.
- OAA (both checkpoints) is not even reliable: physically identical configurations give horizon r 0.3-0.4, lower
  than some wrong rolls. Its real-data panoramas are dominated by session-to-session input differences.
- So the failure decomposes: BatVision = rig-anchored prior; OAA = input-noise-driven. Neither is scene reading.

## 2026-12-05 fix: one roll sign per capture protocol (Codex audit item 6)

The first version chose the roll direction (+64 or -64 px) per pair, which lets a wrong-shift maximum pose as the
"correct" roll and produced positive individual E scores inside negative cell means. The physical rotation direction
is a protocol constant, so `rot_equiv.py` now fits ONE sign per results directory (majority over all pairs, models and
modes; the per-pair sign is still recorded as `pairsign`) and reports E per rotation angle and the number of pairs with
E > 0. On the 2026-11-04 capture (6 pairs, 45 deg) the sign vote is +123 / -117, i.e. there is no consistent rotation
response to fit at all; with the single sign every (dataset, model, mode) cell has mean E between -0.03 and -1.02,
and at most 2 of 6 pairs per cell have E > 0. The cycle-1 verdict (predictions do not roll with the rig) is unchanged
and slightly stronger than first reported.
