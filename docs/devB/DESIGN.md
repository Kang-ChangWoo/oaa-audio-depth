# Developer B design — Acoustic prior from unpaired echoes (branch `devB/acoustic-prior`)

Status: design, 2026-12-08 (HQ org v8, Developer B). Nothing below is a result. Inputs used from `main`:
`RESEARCH_GOAL.md`, `VERIFIED_KNOWLEDGE.md`, `HYPOTHESIS_TREE.md` (failed lineages only), `HQ_QUEUE.md` (reviewer
feedback), the evaluation scripts `experiments/geoprior_20261208/{score_perimage,paired_ci,decisive2_probe}.py` and the
shared training harness flags (`--pair-frac`, `--deterministic`, `--seed-python-rng`). Developer A's design documents and
stage-1 code were not read.

## 1. Problem and the principle that differs from Developer A

**Problem (RESEARCH_GOAL):** panoramic depth from multi-heading binaural echoes with few echo–depth pairs. Cost = test MAE at a
10 % pair budget on Replica off3 (scene-disjoint), plus the accuracy retained under shuffled echo / silence (a model that keeps
its score is generating plausible rooms, not reading the echo).

**Developer A's principle (not used here):** geometry prior on the *decoder* side, learned from depth without audio.

**Developer B's principle:** an **acoustic prior on the encoder side, learned from echoes without depth.** The echo encoder is
pretrained self-supervised on a large pool of *unpaired* echo recordings (Replica train echoes 4 800 + Matterport3D train echoes
28 800 = 33 600 clips, depth never read), with pretext tasks whose targets are physical consequences of scene geometry that are
computable from the waveform alone. Then the pretrained encoder is aligned to depth with the 10 % pair budget.

Why this can work where paired training at 10 % cannot: at 480 pairs the encoder (9.5 M of the 15.4 M parameters: `enc`,
`intra`, `inter`, positional/pose embeddings) must learn *both* how echoes encode arrival-time and inter-channel structure *and*
how that structure maps to depth. The first half needs no depth labels and is where most of the parameters are; the unpaired pool
is 70 x larger than the paired budget. The hypothesis is therefore not "pretraining helps" in general but a specific one:

> **H-B1.** Cross-heading, pose-conditioned prediction of what the *other* microphones hear, and of label-free arrival-time
> structure (first-reflection onset, range-energy profile, interaural level difference), forces the encoder to represent the
> scene geometry that the echo carries. Aligning that encoder with 10 % pairs beats training from scratch at 10 % by >= 5 %
> MAE (paired CI lower bound > 0), and the gain disappears under same-scene echo swap / silence (so it is acoustic evidence, not a
> room prior).

Verified facts this leans on (`VERIFIED_KNOWLEDGE.md`): the clip is exactly the 10 m round trip (58.3 ms); range resolution is
0.57 m per STFT hop (18 frames); first-echo onset tracks the nearest surface (Spearman 0.976); ILD tracks hemisphere depth
asymmetry (rho 0.95, null 0.14). These are the label-free targets.

Failed lineages respected (`HYPOTHESIS_TREE.md`): plain autoencoding is an identity map when the latent has as many numbers as the
target (L1a) — every pretext target here is *lower-dimensional than the input or comes from a different observation*, so identity
is impossible; AFM / backbone swaps are closed — the encoder architecture is the reference `ViewEncoder` + `InterMicAttn`, unchanged.

## 2. Pretext tasks (all label-free; targets derived from the waveform or from other channels)

Input per sample: the r8 group, 4 headings x 2 ears, spectrograms (8, 256, 512), the reference STFT (512/400/160) and the fixed
pose list `POSES["r8"]`. Observation = one (heading, ear) channel, as in the reference model.

| task | what is hidden | what is predicted | from what | why it is geometric |
|---|---|---|---|---|
| **T1 masked-heading modelling** | both ears of 1–2 of the 4 headings (spectrogram zeroed, `obs_valid` false) | the hidden observations' log1p-magnitude at the token grid (16 x 32 tokens x 4 x 4 patch = 64 x 128 map per observation) | fused tokens of the visible observations + the hidden observation's *pose embedding* as query | "what does the room sound like from a heading I did not record" has no answer without the reflector layout |
| **T2 masked patch modelling** | 50 % of the 16 x 16 time–frequency patches inside each *visible* observation | the masked patches (same head as T1) | the observation's own context + the other observations | standard MAE regulariser; keeps local spectro-temporal structure, prevents T1 from relying on a few bands |
| **T3 arrival-structure targets** (for the hidden headings) | as T1 | (a) first-reflection onset frame after the direct spike (sample 49) — energy-envelope threshold; (b) 18-bin log range-energy profile of the echo tail per ear (one bin = one hop = 0.57 m); (c) 8-band ILD (L–R log energy) | same query stream as T1, small MLP heads | these are the quantities the physics check tied to nearest-surface depth and hemisphere asymmetry; predicting them for an *unrecorded heading* requires the layout, not the identity of the recorded clip |

Loss `L = L_T1 + L_T2 + lambda * L_T3`, L1 on standardised targets, lambda = 1 (targets z-scored with pool statistics). Masks are
drawn at heading level (both ears together) so the trivial shortcut "copy the other ear" is removed; T1 queries never see the
hidden spectrogram. The SSL heads (one 2-layer cross-attention block from pose/TF queries into fused tokens + linear patch head +
three MLP heads, ~1 M parameters) are discarded after pretraining.

What is pretrained = exactly the reference encoder path: `enc` (ViewEncoder), `tf_pe`, `pose_emb`, `intra`, `inter` (the
observation-fusion rounds). Nothing in the decoder (`ray_mic`, `q`, `dir_mlp`, `erp`, `up_stages`, `fine_*`, `head`) is touched, so
the stage-2 model is the reference `OAAv2Depth` with an initialised encoder and a scratch decoder, built from `args` as today.

Pool: `data_0422` train split (12 scenes, 4 800 clips) + `data_mp3d` train split (72 scenes, 28 800 clips); MP3D depth is never
loaded (the SSL dataset wrapper returns spectrograms and waveform-derived targets only). Validation/test scenes of both datasets
are excluded from the pool (scene-disjoint stays intact). No capture-defect augmentation in this lineage (CDR is a separate
robustness contribution); only a +-3 dB global gain jitter.

## 3. Stage 2 — alignment with the 10 % pair budget (same protocol as Developer A)

Shared harness and settings, so the arms are comparable with A's table: `--pair-frac 0.1` (fixed permutation seed 12345 shared
by every arm), equal **optimizer steps** to the 100 % reference (400 epochs at 10 %), `--deterministic --seed-python-rng`,
seeds 0 and 1 only, Replica off3, `--nviews 8 --data-mode r8`, validation-only selection, test scored once with
`score_perimage.py` and compared with `paired_ci.py` (GO bar: relative >= 5 % and CI lower > 0).

| arm | encoder init | encoder during stage 2 | decoder |
|---|---|---|---|
| S  (scratch, protocol baseline) | random | trained | scratch |
| B0 | SSL, T2 only (plain multichannel MAE, no pose query, no T3) | fine-tuned, lr x 0.1 | scratch |
| B1 | SSL (T1+T2+T3) | fine-tuned, lr x 0.1 | scratch |
| B2 | SSL | frozen for the first half of the steps, then lr x 0.1 | scratch |
| R  (reference) | 100 % pairs, 40 ep | — | — (0.2368 m, VERIFIED) |

If a deterministic scratch arm with the same `--pair-frac` permutation and seed already exists on `main` with a `perimage_test`
json, it is reused instead of re-run (same harness, same split, same sample order) — a shared baseline, not a shared method.

## 4. Decisive controls (what would make the gain *not* an acoustic prior)

1. **Reading the echo** (`decisive2_probe.py` on B1/B2): correct / same-scene swap / silence / pose +15 deg. GO requires the
   10 % gain to vanish under same-scene swap and silence (MAE rises to at least the scratch arm's level under those conditions).
2. **Pose-shuffled SSL** (control for T1/T3): pretrain with the pose list permuted at random per sample, so "what the other heading
   hears" is no longer conditioned on *which* heading. If B1 keeps its gain, the ingredient is generic spectrogram denoising,
   not cross-heading geometry; the claim is then narrowed to "masked echo modelling".
3. **Time-scrambled SSL** (control for arrival structure): pretrain on spectrograms whose frames are shuffled in time (destroys
   onset/range structure, keeps spectral statistics). If the gain survives, T3's physical story is wrong.
4. **Pool size** (the paper figure): SSL on Replica-train echoes only (4 800) vs + MP3D (33 600). An acoustic prior should scale
   with unpaired echoes; if it does not, the gain is a Replica-specific initialisation effect.
5. **Budget curve** (only after GO): 10 % → 30 % → 100 % pairs; the SSL gain is expected to shrink toward 0 at 100 %.

Controls 2–5 run only after control 1 and the GO bar pass (sequential investment, HQ v8 §4).

## 5. Pre-registered decision rule (test set touched once per arm, after validation selection)

- **GO:** B1 or B2 vs S at 10 %: relative MAE reduction >= 5 % with paired-bootstrap CI lower bound > 0 on *both* seeds, and
  control 1 shows the gain vanishing under same-scene swap and silence. → run controls 2–4, then report to the Research Conference
  as a candidate to *combine* with the decoder-side prior (orthogonal parameters: encoder vs decoder).
- **PIVOT:** 2–5 % or CI straddling 0 on one seed → one change of the pretext mix (drop T2, or T1-only vs T3-only ablation) with a
  new pre-registration; no architecture change.
- **KILL (method):** < 2 % on both seeds, or gain retained under same-scene swap → record in `HYPOTHESIS_TREE.md` as lineage
  L-B1 failed with the measured reason (which control broke); the next lineage must use a different principle (e.g. contrastive
  position identity across heading subsets), not a renamed variant.

Expected magnitude (prior, not a result): self-supervised audio pretraining typically returns 5–20 % relative gains at 10 %
labels in classification; for metric depth regression there is no published number for echoes, so 5 % is the floor we commit to,
and anything below is reported as such.

## 6. Nearest prior work and the exact difference (literature check 2026-12-08, subagent with web verification)

| work | what is pretrained / learned, from what | gap to ours |
|---|---|---|
| VisualEchoes (Gao et al., ECCV 2020) | an *image* encoder, pretext = which of 4 headings an echo came from, needs paired RGB + echo (Replica, SoundSpaces); RGB-only depth RMSE 0.332 vs 0.360 scratch | audio is the supervisor, never the pretrained modality; single heading; no label-budget curve |
| SSL-SAR (Yang & Li, arXiv 2312.00476 / TASLP 2024) | cross-channel STFT reconstruction: mask 50 % of frames of one mic, reconstruct from the other; passive speech through simulated/real RIRs; few labelled rooms beat scratch on TDOA/T60 | **closest objective** (cross-channel masked reconstruction) but passive sources, 2 mics at one pose, scalar room parameters, no depth maps, no emitter |
| GRAM (van der Heijden group, arXiv 2506.00934) / AudioSphere (NeurIPS 2026) | multichannel MAE on spatialised AudioSet (binaural / FOA), mask 0.8, reconstructs ILD cues; strong SELD transfer | passive source localisation, single pose, no active echo, no depth |
| Audio-MAE (NeurIPS 2022), M2D, BEATs | mono masked spectrogram / latent prediction on AudioSet | mono, semantic events; room-level factors decode poorly (Chen et al., Interspeech 2026 probe) |
| Beyond Image to Depth (CVPR 2021), BatVision (ICRA 2020), Zhu et al. 4-heading RGB+echo (2022/23), PANO-ECHO (2024) | fully supervised echo(+RGB) → depth | no pretraining, no label-efficiency study |
| SAGENet (IROS 2025) | supervised echo-only depth with GCC-PHAT angular-spectrum cues as *inputs* and a cue-consistency loss | physics cues are inputs, not self-supervised targets; no pretraining |
| EchoDiffusion (AAAI 2025) | supervised diffusion conditioned on a *speech* Wav2Vec encoder | off-the-shelf speech SSL, not echo-domain |
| V2E-CCL (Ismail et al., CVPR 2026 Findings) | echo student distilled from a frozen RGB teacher + contrastive + material heads | the visual-teacher contrast; prior comes from RGB |
| Developer A (this project) | depth decoder pretrained on depth without audio | the orthogonal half; ours is echoes without depth |

What has not been done (and is therefore the claim surface, if the experiments support it): (1) pretraining an *echo* encoder on
unpaired echoes with no depth and no RGB, then aligning to depth; (2) a label-efficiency (pair-budget) curve for echo-to-depth;
(3) pose-conditioned cross-heading masked modelling for active echolocation; (4) first-arrival / range-profile / ILD structure as
*pretraining targets* rather than hand-crafted inputs; (5) any pretraining for multi-heading panoramic echo-only depth.
SSL-SAR and GRAM are the baselines-in-spirit: if asked "is this just multichannel MAE", the pose-shuffled and time-scrambled
controls (§4) are the answer, and a plain multichannel-MAE arm (T2 only, no pose conditioning, no T3) is added as **B0** so the
difference is measured, not argued.

## 7. Resources, milestones, cost accounting

| milestone | compute | wall | output |
|---|---|---|---|
| M0 CPU checks (no GPU): target extraction (onset / range profile / ILD) on 200 train clips, sanity vs depth (must reproduce the verified correlations within +-0.05), mask/shortcut check (T1 target not predictable from the same heading's other ear) | CPU, OMP 8 | 2 h | `experiments/devB_acoustic_prior/checks/*.json` |
| M1 SSL pilot: pool = Replica + MP3D train echoes, 6 epochs (≈ 200 k clip passes, about the reference run's exposure) | 1 x 3090, ~8 h | 1 day | `ssl_b1_s0/last.pth`, loss curves, pool-size variant later |
| M2 stage-2 arms at 10 %: B1, B2 (seeds 0, 1) + S if not reusable | 1 x 3090 per arm, ~7.5 h each (equal optimizer steps) | 2 days on 2 cards | perimage test jsons, paired CI vs S |
| M3 control 1 (probe) | CPU/1 GPU-h | — | probe jsons |
| M4 controls 2–4 only after GO | 3 SSL variants x 8 h + 3 x 7.5 h stage 2 | 3 days on 2 cards | ablation table, pool-size figure |

GPU request to HQ: **2 cards for ~4 days** (M1–M3), one node, seeds <= 2, OMP 4–8, CPU-bound target extraction kept under 8
threads. Every run records git SHA, args, step count and wall-clock in `experiments/devB_acoustic_prior/RUNS.md`.

## 7b. M0 outcome (2026-12-08, CPU, 200 Replica train clips, `experiments/devB_acoustic_prior/checks/`)

| check | result | consequence |
|---|---|---|
| onset detector vs nearest surface | Spearman 0.93 (global nearest) / 0.79 (heading hemisphere) at -20 dB, skip 96 samples; -30 dB saturated at the skip boundary (0.35) | detector fixed at -20 dB / 96 (`onset_sweep_*.json`); onset is a usable label-free target |
| 18-bin range-energy profile vs hemisphere depth histogram | mean per-clip Spearman 0.81 | strongest label-free target; kept at full weight |
| broadband ILD vs left-right mean-depth asymmetry | rho -0.34 (yaw sign -1), permutation null 95 % 0.06 | carries hemisphere-scale information with the physically expected sign; weaker than the verified cosine-fit number (different statistic) |
| T1 copy shortcuts (L1 on the 64 x 128 log1p grid) | pool mean 0.072, mirror heading 0.074, +-90 deg heading 0.117; target std 0.21 | copying another heading is no better than the pool mean: the task is not solvable by copying; the SSL T1 loss must fall well below 0.072 to show learning |
| yaw sign convention of the ERP | sign -1 fits onset and ILD better | used only in the checks; the model keeps the dataset's pose list |

## 7c. PREREG — budget justification before any large run (HQ rule 10a, 2026-12-08)

**M1 SSL pilot = 6 epochs over 33 600 clips (≈ 200 k clip passes, bs 4 x accum 4 = 16 clips per optimizer step, ≈ 12 600 steps).**
- Why this budget: it equals the exposure of the reference 100 % run (40 ep x 4 800 = 192 k clip passes), so the pretrained encoder
  has seen as many echoes as the fully supervised encoder — a like-for-like "unpaired instead of paired" comparison. Masked
  modelling literature trains far longer (Audio-MAE 32 ep on 2 M clips), so 6 epochs is the *lower* end, not a generous budget.
- Cheaper alternatives considered: (i) a 1-epoch pilot (33 k passes, ~1.3 h) with a convergence curve logged every 50 steps —
  **adopted as the first stop**: if T1 has not dropped below the copy baseline (0.072 in log1p units, M0) by the end of epoch 1,
  the run is stopped and the task mix is revisited before spending the remaining 5 epochs; (ii) early stop when the T1+T3 loss
  improves < 1 % over an epoch; (iii) Replica-only pool (4 800 clips, 40 ep) as the small variant — kept as the pool-size
  control, not as the pilot, because it answers a different question.
- Convergence evidence to be recorded: loss curves (T1, T2, T3) per 50 steps in `log.txt`, the epoch-1 vs epoch-6 encoder both
  saved, so stage 2 can be run from the epoch-1 checkpoint if the curve is flat.

**Control 4 (pool size), moved forward (HQ 2026-12-08: run independent controls in parallel):** SSL B1 objective on Replica train
echoes only (4 800 clips), 40 epochs = 192 k clip passes = the same exposure as the Replica+MP3D pilot, seed 0, one card
(`launch_n12_poolctrl.sh`, intended for n12 where Replica is local). Budget ≈ 8 h; the comparison is B1(Replica-only) vs
B1(Replica+MP3D) at 10 % pairs: if the larger unpaired pool does not help, the gain is an initialisation effect, not a prior.

**M2 stage 2 = 400 epochs at 10 % pairs (480 items) = 192 k clip passes = the reference optimizer-step count.**
- Why: the protocol (VERIFIED_KNOWLEDGE: equal epochs at 10 % under-trains, val 1.65 m at 225 steps) and comparability with
  Developer A's arms, which use the same step count. Deviating would make the two developers' tables incomparable.
- Cheaper alternative adopted for ordering: a 25 %-step pilot (100 ep) on seed 0 for S and B1 first; only if B1 < S on
  validation at 100 ep do both seeds run the full schedule. A 25 % pilot that already shows B1 ≥ S (worse) on validation stops the
  arm (PIVOT per §5) before 3 x 7.5 h are spent.
- Per-arm cost recorded in `experiments/devB_acoustic_prior/RUNS.md` (steps, wall-clock, GPU, SHA).

## 7d. Method V2 / V3 candidates, pre-committed before the stage-2 verdict (HQ v8: solvable failure -> next version, not a renamed retry)

Each candidate is tied to a specific failure signature of V1 (B1 vs S at 10 % pairs); none is run unless its signature appears.

| failure signature of V1 | diagnosis | V2 (one change) | why it addresses the signature |
|---|---|---|---|
| B1 ≈ S on validation at epoch 100 and 400, SSL losses healthy | the pretrained features are not what the scratch decoder can use (interface mismatch), or the lr x 0.1 pins the encoder | V2a: encoder lr x 1.0 (no multiplier) and B2-style freeze for the first 25 % only | separates "features useless" from "features never adapted"; costs one arm |
| B1 > S early (epoch 100) but S catches up by 400 | the prior speeds up learning but adds no information at this budget (same reading as A's decoder-init arms) | report as "faster, not better"; move the budget curve down to 3 % pairs where speed-up and ceiling separate | the claim surface becomes the pair-budget curve, which is where a prior is supposed to matter |
| B1 gain survives the pose-shuffled control (control 2) | the useful part is generic masked spectrogram modelling, not cross-heading geometry | V2b: drop T1/T3, keep T2 with a higher mask ratio (0.75-0.9, CroCo/Audio-MAE range) and heading-level masking | claims narrow to "masked echo modelling"; the ablation table stays honest |
| B1 gain vanishes under time-scrambled SSL (control 3) but T3 alone (no T1) gives the same gain | arrival-structure targets carry the information; cross-heading prediction is redundant | V2c: T3-only pretraining with per-heading 90-deg sector range profiles upgraded to A's 16 x 32 range-support interface as the target (the Research Conference combination) | makes the acoustic side produce A's evidence object directly, with no depth |
| T1 loss plateaus near the copy baseline in epochs 2-6 (pixel targets too noisy) | regression to exact log-magnitudes is dominated by unpredictable fine structure | V3: latent targets with an EMA teacher (M2D-style, RELATED_WORK A.4) for the hidden heading | predicts what is predictable about the hidden heading; one principle change, documented in RELATED_WORK |

## 8. Risks and how they are caught

- *Shortcut: predicting a heading from its mirror heading.* Masks drop whole headings and their mirrors are different headings;
  M0 measures how well a hidden heading is predicted by a nearest-neighbour copy of a visible one (must be far from the SSL loss floor).
- *Pool mismatch:* MP3D clips use WINDOW 2823 vs Replica 2799 (both resized to 512 frames); the SSL wrapper applies each
  module's own STFT so the token grid is identical; a per-dataset flag is not fed to the encoder.
- *Under-training at 10 %:* equal optimizer steps, not epochs (the recorded process failure).
- *Nondeterminism 9 %:* `--deterministic --seed-python-rng` in every arm; two seeds.
- *Leakage:* no validation/test scene of either dataset enters the pool; MP3D depth files are never opened by the wrapper (asserted).
