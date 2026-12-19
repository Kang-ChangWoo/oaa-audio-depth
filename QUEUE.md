# QUEUE — HEAR360 (session structure v9, 2026-12-17)

The only work list for HEAR360. The team lead (geoprior session) owns this file and may reorder or rewrite it.
Claim an item by committing its owner and status first; an item owned by another session is not done elsewhere.
Results are re-scored from raw per-image files by the independent verifier before they are reported.
Created 2026-12-17 13:40 KST by the independent verifier, transferring the open items of `HANDOVER_MACMINI_20261216.md` (branch `handover/macmini-20261216`),
because no queue existed. `PAPER_DIRECTIVE_20261216.md` was not found on any branch.

Status words: **decision** = needs HQ / Changwoo (above 10 GPU-h, reopens a closed direction, or changes the paper claim); **on request** = run only if
the lead or a reviewer asks; **pending** = free to claim; **running**, **done**, **INVALID**.

| ID | 내용 | 담당 | 상태 | 등록 커밋 | 결과 커밋 | 카드 |
|---|---|---|---|---|---|---|
| Q1 | MP3D 8 ch `oaa_r8_yf` seed 1 (stored seed 0 0.7035 m), then same recipe with old heading labels; ~34-42 GPU-h per run. Command and args guard prepared (devB a3ad80e). Reading must be registered before launch (8-ch seed floor 0.030 m). Open choice: deterministic or not. Only needed if the paper returns to a performance claim. | — | decision (>10 GPU-h, claim scope) | — | — | — |
| Q2 | (superseded by Q10) Generic vs spherical-read recheck on `oaa_r8_yawflip` (Replica, physical heading labels, test 0.2445 m), ~2 GPU-h, no retraining. Reopening condition of the closed sphfield line. | — | decision (closed direction) | — | — | — |
| Q3 | E1b echo-fit rerun with a channel-shared delay network and a direction gate, ~0.1-0.2 GPU-h; second look at test (say so in the registration). | — | decision (closed direction) | — | — | — |
| Q4 | ViT and ResNet seed 1 on MP3D 8 ch (~2.8 / 1.8 GPU-h) to complete the A1 retraining table; both stored checkpoints show the gap in 9/9 scenes. | — | on request | — | — | — |
| Q5 | A5 seed 1 (raw phase, relative pose; ~8.2-8.4 GPU-h each). | — | decision (above the 3 GPU-h row limit of the handover; queue entry needed under v9) | — | — | — |
| Q6 | Second Replica 8 ch pair for A10 (~8 GPU-h). | — | decision (as Q5) | — | — | — |
| Q7 | EchoDiffusion seed 1 on MP3D (~10 GPU-h). | — | decision (as Q5) | — | — | — |
| Q8 | devB corrected MP3D SSL pair (`--stem-stride1 --vdrop-kstep 1`, ~35 GPU-h per run). | — | decision (on hold for Changwoo since 12-12) | — | — | — |
| Q9 | **Priority 1 (HQ 12-19).** Clean R2 seed-1 pair: `bash experiments/ambi_20261213/launch.sh <card> amb5 1` and `... ssyn8 1`, then `score.sh`; ~4 GPU-h (cap 6). Rule in `experiments/ambi_20261213/README.md` Amendment 5: keep only if amb5 beats ssyn8 by >= 0.018 m on test with all three scenes in the seed-0 sign, else stop the line. Needs `env.hb.sh` + `AMBI_CACHE` (present only in the Developer B / n1 containers, not in the lead's n4 container). | HEAR360 real-data (n1), assigned by lead | pending (assigned) | this commit | — | n1 (hq-gpu claim) |
| Q10 | **Priority 2 (HQ 12-19; reopens closed sphfield per its own registered condition, so Q2 is approved).** G vs Fphys on `oaa_r8_yawflip` (physical heading labels), ~2 GPU-h, no retraining (`experiments/sphfield_20261214/README.md`, reopening condition). Needs `env.hb.sh`. Supersedes Q2. | HEAR360 real-data (n1), assigned by lead | pending (assigned, after Q9 or in parallel) | this commit | — | n1 (hq-gpu claim) |
| V0 | Independent re-scoring of every new result in this list from its per-image files (score_perimage / paired_ci / block CI). | verifier (devB) | standing | — | — | CPU |

Lead note 2026-12-19 (geoprior session, n4): direction = diagnostic paper (HQ). The lead's container has no free card
(n4 cards 4 and 5 are held by processes of another container) and no `env.hb.sh`, so Q9 and Q10 are assigned to the
n1 real-data session; the lead writes registrations, reads results after the verifier re-scores them, and keeps
PAPER_STATUS.
