# Handover from the Mac mini session "hear360" to the node session (2026-12-16)

Written 12-16 07:5x KST on the Mac from a fresh GitHub clone, because n1 did not answer SSH from the Mac at 07:49 (connection timed out; n4 and n16 too).
So the state below of n1 is the last one verified, at **12-15 21:05 KST**. Check it again before relying on it.

Scope of this session: the HEAR360 manuscript (`docs/HEAR360_DIAGNOSTIC_DRAFT.md`), its claim table (`paper/CLAIMS.md`) and the manuscript
rows in `experiments/diagrows_20261215/README.md`. hear360-b owns `experiments/readrows_20261215/` (rows 7, 8, 11) and its own designs
(echofit, sphfield, ambi). Every run of both sessions is in `HANDOVER_20261213.md`.

## 1. Running experiments
**None.** At 12-15 21:05 KST all eight n1 cards showed 0 MiB, the lock directory `gpulock_n1/` was empty, and the last two runs (row 10) had
written `CARD4 DONE err=0` and `CARD5 DONE err=0`. No PID, no lock name to take over. Nothing was started after that.

## 2. Registered before results, not yet run
**None.** Rows 1-6, 9 and 10 are registered and have results. No row is registered without a result.

## 3. Next items, in priority order
1. **Needs HQ approval (above 10 GPU-h).** Seed 1 of `oaa_r8_yf` on MP3D 8 channels (stored run 0.7035 m, one seed: better than the published checkpoint by
   0.043 m and than EchoDiffusion by 0.054 m, 8 of 9 scenes each), then the same recipe with the old heading labels. About 34-42 GPU-h per run by file times.
   Recommended first if the paper is to claim performance; not needed for the diagnostic draft. Register the reading before launch (seed floor at
   8 channels is now 0.030 m, row 10).
2. **Closed direction; HQ decision.** Generic vs spherical read re-check on `oaa_r8_yawflip` (Replica, physical labels, weights stored, test 0.2445 m),
   about 2 GPU-h. hear360-b's line. Do not run without the decision.
3. **Within the row limit, low value.** ViT and ResNet seed 1 on MP3D 8 channels (about 2.8 / 1.8 GPU-h). Not run: both stored checkpoints have the
   gap in 9 of 9 scenes with a smallest scene gap of 0.23 / 0.17, above EchoScan's 0.14, which held. Run only if asked to complete the table.
4. **Above the 3 GPU-h row limit.** A5 seed 1 (raw phase, relative pose; about 8.2-8.4 GPU-h each), a second Replica 8-channel pair for A10 (about 8),
   EchoDiffusion seed 1 on MP3D (about 10). Report to HQ rather than start.

## 4. Open judgements
- **No ranking against EchoDiffusion anywhere.** Replica 8 channels: matched seeds +0.0222 / +0.0033 m, mean 0.0128 m < 0.0183 m (row 6, L2).
  MP3D: published margins 0.0079 / 0.0105 m are below the seed gaps (0.0186 m at 4 channels, 0.0301 m at 8 channels for BatVision).
- **MP3D 8-channel published row (0.7467 m) is a selected outcome:** ten stored repeats score 0.905-0.998 m (row 4).
- **Central measurement:** audio skill over the train-mean map sits at azimuthal orders <= 3. Holds for every retraining checked except EchoScan on
  Replica (1 of 3, row 6, fails in apartment_2). MP3D: OAA 10 of 10, BatVision 2 of 2, EchoScan 2 of 2; EchoDiffusion, ViT, ResNet one checkpoint.
- **Heading labels:** every stored checkpoint was trained with 90 / 270 swapped (exact roll check, 600 of 600 pairs); no measurable effect on the
  generic model (row 2). Disclosed in the draft. Training with physical labels needs `--yaw-flip`.
- The BatVision 8-channel MP3D seed gap (0.030 m) may include a code-version difference: the stored run's code version is not recorded.
- Whether the paper stays diagnostic or returns to a method claim is HQ's / Changwoo's decision; item 1 depends on it.

## 5. Rules to keep
- Seeds: at most 2. Register the reading (commit and **verified push**) before any result is seen.
- Never delete INVALID or failed outputs: mark them (e.g. `eco_r8_s1_failedstart`, `_INVALID` npz names).
- Do not reopen closed directions (spherical read form; echo re-fit) without HQ's decision. Above 10 GPU-h: report to HQ, do not start.
- No runs to fill idle cards. If nothing registered remains, report that the list is finished.
- Times in the report and ledger from `date` output. **The n1 container clock is UTC and has no time zone data:** use `TZ=KST-9 date`.
- Old session folders and the old checkout are read only (no edit, checkout, pull, stash or delete). Do not type into or kill old tmux sessions or their processes.
- No credentials or tokens copied or printed; no new personal data (e-mail) in commits; no external submission or public post.
- Cards: n13 forbidden, n9 unreachable, n14 card 4 broken, n16 card 4 shared, n7 `/data2` full, w27 home full. n4 cards 4/5 are hear360-b's; this session used n1 4 and 5.

## 6. Where things are (n1, container `changwoo_audio_n1`)
- Work clone: `shared_audio/hear360_ho1213` on the NFS storage (this repository). Old checkout with all stored checkpoints, read only: `shared_audio/hear360`
  (`comparison/`, `comparison_mp3d/`, `comparison/nonselected/`, `comparison_geoprior/`).
- Off-repo on n1 local disk, `changwoo/ho1213_logs/`: `dr_env.sh` (sets CKPT_ROOT, MP3D_ROOT, DIAG_OUT, HF_HOME, PY, EPY), launch scripts `run6.sh`, `run10.sh`,
  logs `r6_*.out`, `r10_*.out`, status files `dr6_status`, `dr10_status`; per-image score files in `diagrows/` (`spec_<data>_<run>.npz`);
  trained runs in `runs/` (`eco_r8_s1`, `eco_r8_s1_failedstart` kept, `sphT1_Fmeas_s0`, `mp3d/bat_r8_s1`, `mp3d/es_r8_s1`).
- GPU claim on n1: `hq-gpu` does not work there. Lock with `( set -C; echo <session>:<tag> > gpulock_n1/<card> )` in `changwoo/`, check `nvidia-smi` right before,
  remove the file when the job ends (the launch scripts do this). Run inside tmux (session `ho_hear360` was used).
- EchoDiffusion with bf16 needs the torch 2.8 environment `echodiff_env_n6copy` (copied from n4); the original `echodiff_env` (torch 1.13) fails.
- n1 local disk was at 100 % with about 27 GB free (12-15).
- Readers: `read_row6.py`, `read_row9.py`, `read_row10.py` (no GPU) apply the registered criteria to the npz files; `skill_spectrum.py` scores a run
  (gate: table MAE within 0.002 m of the archive).

## 7. Commits of this session on 12-15
82f5a22 / 5de7b04 (rows 1-2), 2514ff9 (row 3, sign check), d98953a (rows 4-5, claim table), daa7649 (row 6 registered), daebb7f / c3261fd (row 6 L1 / L2),
dc46b26 (row 9 registered), 256613c (row 9 result, row 10 registered), ba263a9 (UTC-to-KST time correction), 4bbefba (row 10 result).

---

# Handover from the Mac mini session "hear360-b" to the node session (2026-12-16)

Appended 12-16 07:53 KST on the Mac to the same branch and file (hear360's part above is unchanged). n1 and n4 did not answer SSH from the Mac
or from w27 at 07:50 (port closed), so the node state below is the last one verified, at **12-15 21:22 KST**. Check it again first.

Scope: HEAR360 part B (direction x frequency x time conditioned acoustic field) and C (echo time and energy coupled to distance), binaural input only
(Ambisonics is motivation / upper reference, never input or contribution), plus manuscript rows 7, 8 and 11 for hear360's draft.
Own folders: `experiments/echofit_20261215/`, `experiments/readrows_20261215/`, `experiments/sphfield_20261214/`, `experiments/ambi_20261213/`.

## 1. Running experiments
**None.** Last run: row 11 on n1 card 6, ended 12-15 20:28 KST (`rc 0`), lock file `gpulock_n1/6` (content `hear360b:row11`) removed by its script.
At 12-15 21:22 KST all n1 cards showed 0 MiB and no lock of this session existed; n4 cards 4 / 5 were idle with no `hq-gpu` lock of this session.
No PID or lock name to take over.

## 2. Registered before results, not yet run
**None.** E1 (echo fit), rows 7, 8, 11 are registered and have results. Two follow-ups are written as proposals only, not registered (section 3).

## 3. Next items, in priority order
1. **E1b, echo fit rerun with the direction defect fixed. Closed form; needs HQ's decision. Recommended.** Proposal text: `experiments/echofit_20261215/README.md`,
   end of "Defect found after scoring". Channel-shared delay network (class `Shared` in `diag_forward_direction.py`), one added gate (interaural level
   correlation on held-out train scenes >= 0.6 at 0.5-2 m, and S clearly above S-dirshuf), larger lambda values in the grid, R1 / R2 unchanged. About
   0.1-0.2 GPU-h with the cached predictions. It would be the **second look at test** for this idea: say so in the registration. Why: E1 tested delay-only
   correction; part B (direction) was never tested because the echo model learned no direction.
2. **G vs Fphys spherical-read recheck on `oaa_r8_yawflip`. Closed form; needs HQ's decision.** This is the reopening condition written in
   `experiments/sphfield_20261214/README.md` (status line): a Replica reference with physical heading labels exists with weights (test 0.2445 m), so only
   G vs Fphys on that checkpoint, about 2 GPU-h, no retraining. Same as hear360's item 2; one session only.
3. Nothing else of this line is open without a decision. Manuscript rows left for both sessions are in hear360's section 3.

## 4. Open judgements
- **E1 is closed by its rule but only for delay-only correction** (corrected 0.2376 vs 0.2377 m). Not a negative result on direction-wise echo fitting.
  Train-only check: a linear fit with physical headings predicts interaural level with corr 0.88-0.92; the channel-shared network reaches 0.84-0.89.
- **Spherical read (T1) is closed only on the frozen encoder trained with swapped 90 / 270 labels** (Fphys 0.2659 vs generic 0.2437 m; frl_apartment_5 is
  where it loses). Why only that scene: unknown.
- **Ambisonic order 5 vs binaural from the same render: +0.0853 m** (clean, ssyn8). Motivation / upper reference only, per Changwoo's FB1214.
- **Row 7 (A3):** coarse direction summaries hold on Replica (6 of 6 families) and on MP3D for none (0 of 6). Why MP3D is worse: unknown.
- **Rows 8 and 11 (A9):** the audio output beats a layout prior fed by its own 24 sector means on Replica test (+0.119 / +0.106 m) and MP3D test (+0.049 / +0.061 m).
  On MP3D the gap is the same size for weak repeats, so it does not measure echo reading; echo vs decoder is not separated. On MP3D the oracle prior
  (GT sector means, 0.585 m) beats both models, so coarse layout is a large part of the MP3D error.

## 5. Rules to keep
Same as hear360's section 5, plus: per row at most 3 GPU-h under NEXT_ALL_20261215; register a direction gate whenever a design claims direction (the E1
omission); n4 cards 4 / 5 (and n7 4 / 5, not used) are this line's, claimed with `hq-gpu claim n4 <card> hear360b:<tag>`; on n1 use the `gpulock_n1` ledger.

## 6. Where things are
- Work clone (NFS storage, reachable from `changwoo_audio_n4` and `changwoo_audio_n1`): `hb_20261213/oaa-audio-depth`. Untracked `env.hb.sh` there holds the
  machine paths (never commit it; the repository is public).
- n4 local disk: `hb_e1/echofit_cache` (cached reference predictions and E1 models, about 310 MB) for E1b.
- n1 local disk: `changwoo/hb_readrows/` (launch scripts `go.sh`, `go2.sh`, `go11.sh` with the environment paths; logs `run.log`, `rest.log`, `row11.log`;
  per-image `cols_*.npz`, `row11_*.npz`; MP3D train maps `mp3d_train_maps_64x128.npz`).
- Codex for larger code: `/root/bin/cx` (full path inside tmux), model `gpt-6.2-sol`. Review its output before any run.

## 7. Commits of this session (12-14 to 12-15)
ab7723a, 03b0e5a (Fphys), 0a8b89e (ssyn8), a25e866 (R1218-4 limits), 3fe515f / f570b78 (E1 registration, amendment), 9415425 / f5b61a9 (E1 result, diagnostics),
3902f3a / e356405 (rows 7-8), 79626df / d4a8182 (row 11), 8739459 (row 11 note).
