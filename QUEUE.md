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
| Q2 | Generic vs spherical-read recheck on `oaa_r8_yawflip` (Replica, physical heading labels, test 0.2445 m), ~2 GPU-h, no retraining. Reopening condition of the closed sphfield line. | — | decision (closed direction) | — | — | — |
| Q3 | E1b echo-fit rerun with a channel-shared delay network and a direction gate, ~0.1-0.2 GPU-h; second look at test (say so in the registration). | — | decision (closed direction) | — | — | — |
| Q4 | ViT and ResNet seed 1 on MP3D 8 ch (~2.8 / 1.8 GPU-h) to complete the A1 retraining table; both stored checkpoints show the gap in 9/9 scenes. | — | on request | — | — | — |
| Q5 | A5 seed 1 (raw phase, relative pose; ~8.2-8.4 GPU-h each). | — | decision (above the 3 GPU-h row limit of the handover; queue entry needed under v9) | — | — | — |
| Q6 | Second Replica 8 ch pair for A10 (~8 GPU-h). | — | decision (as Q5) | — | — | — |
| Q7 | EchoDiffusion seed 1 on MP3D (~10 GPU-h). | — | decision (as Q5) | — | — | — |
| Q8 | devB corrected MP3D SSL pair (`--stem-stride1 --vdrop-kstep 1`, ~35 GPU-h per run). | — | decision (on hold for Changwoo since 12-12) | — | — | — |
| V0 | Independent re-scoring of every new result in this list from its per-image files (score_perimage / paired_ci / block CI). | verifier (devB) | standing | — | — | CPU |
