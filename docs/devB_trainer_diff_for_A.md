# devB `train_oaa.py` (branch devB/acoustic-prior, d6f1261) vs A's `experiments/geoprior_20261208/train_geo.py` (main, 4647a65)

Handed over at HQ's request (review 3, 2026-12-10). Reproduce: `diff -u train_oaa.py <(git show origin/main:experiments/geoprior_20261208/train_geo.py)` from a devB checkout (280 diff lines, 14 hunks).

**Default path (no devB/geo flags, `--pair-frac 1.0`) is identical** apart from refactoring: the training step, schedule (`LambdaLR` warm-up + cosine over `epochs * ceil(len(train)/accum)` optimizer steps), EMA, `quick_val`, best/last saving and the deterministic seeding are the same code. So at full pairs the 0.2376 (B, seed 0) vs 0.2504 (A, seed 0) gap is a RECIPE difference, not a harness difference -- see item 1.

| # | difference | where it matters | effect on comparisons |
|---|---|---|---|
| 1 | **recipe, not code:** B's 100 % arms pass `--warmup-ep 4`; A's Phase F passes `--warmup-ep 8` (= `configs/replica/oaa_r8_fin.json`). B also uses the DATA loader default `--num-workers` (repo default), A `NW:-6`. | every full-pair comparison | the only recipe difference at full pairs; warmup 4 + determinism reproduced the published 0.2368 on seed 0 (0.2376) but gave 0.2514 on seed 1 -> the published number is one draw from a ~0.014 m spread; worker count could matter for determinism of the augmentation RNG (unverified) |
| 2 | **pair-frac subset loader:** B builds the full train loader first (`_ld("train", ...)`) and takes `tr.dataset`; A constructs `_DM.RotSet("train", dmode)` directly. Both then draw the subset with a fixed generator (12345), `shuffle=True, drop_last=True, pin_memory=True`. | only `--pair-frac < 1` | same subset indices; B's extra full-loader construction may change the RNG stream (dataset init / worker seeding) -> a candidate reason why A's 10 % scratch (0.3149) and B's (0.3599, recipe also differs: warm-up 80 vs 40) disagree. Not tested. |
| 3 | **validation skipping:** B's `--val-every N` still enters the logging branch every epoch and writes `val_mae_m: null` for skipped epochs; A skips the whole block. Both validate on the last epoch. | `--val-every > 1` (10 % / 3 % runs) | best.pth selection identical in principle; history files differ in format only |
| 4 | **devB-only flags:** `--freeze-enc-frac` (B2 arm), `--inst-norm` placement (both have it; comment text differs) | B arms only | none at default |
| 5 | **geo-only flags:** `--geo-dec-init`, `--geo-dec-freeze`, `--geo-dec-freeze-random`, `--shuffled-echo` (rolls echoes across the batch), `--range-evidence`, `--extra-plane-zero-init`, `--rel-pose-inter`, `--ipd-const` (`_ipd_planes()` wraps the loader's phase planes) | A arms only | none at default |
| 6 | **encoder-only init:** same flag names and prefixes; A adds an assertion that every loaded key is an encoder-path key and prints whether the decoder is seeded or stage-1 | `--init ... --init-encoder-only` | semantics identical; A's check is stricter |
| 7 | **enc-lr-mult:** same two-group AdamW; A asserts it is not combined with `--param-lr-mult` | `--enc-lr-mult != 1` | identical |

Suggested single check (CPU, minutes): run both trainers with `--epochs 1 --deterministic --seed-python-rng --seed 0 --warmup-ep 8` on the same machine and compare the epoch-0 loss to 6 decimals; equal -> item 1 alone explains the full-pair gap.
