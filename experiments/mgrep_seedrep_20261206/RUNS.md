# RUNS — mgrep seed replication of the mic-count ("micgain") curve (started 2026-12-06)

Question: are the fixed-epoch seed-0 findings "18 channels is the optimum" (C1) and "18 -> 20 -> 24
degrades" (C2) seed noise? Pre-registered verdict rules: header of `hq_launch/mgrep_eval.sh`
(written before any run finished). Data module `data_micgain`, STFT hop 44, 40 epochs, scored at
`last.pth` (fixed epoch). Exact arguments: each run's `train_done.json["args"]` / `manifest.json`
under `comparison_0820/<run>/` (not in the repo). Seed-0 reference (test MAE, m): m14 0.2701,
m18 0.2541, m20 0.2612, m24 0.2792. Nodes are labelled as in `experiments/geoprior_20261208/RUNS.md`
(node C = this session's own node).

| run | node | status at 2026-12-08 08:10 UTC | note |
|---|---|---|---|
| `0820_mgrep_m14_s1` | started node C, resumed node A | done (40 ep; best val 0.2833) | eval attempted on node A produced no `compare.json` row: **unresolved**, log requested from HQ (suspect: missing AFM weights path) |
| `0820_mgrep_m18_s1` | node C | running | |
| `0820_mgrep_m20_s2` | node C | running | |
| `0820_mgrep_m18_s2` | resumed node A | running, ep 34 | 1.7-2.3 h per epoch |
| `0820_mgrep_m20_s1` | resumed node A | running, ep 31 | |
| `0820_mgrep_m24_s1` | resumed node A | running, ep 27 | |

History, kept: the four node-A runs were first started on node C, stopped by HQ on 2026-12-07
and resumed from `last.pth` on node A (`resume_*` logs inside each run directory); no run had two
writers. No verdict yet: C1/C2 are read only when all six runs have a test row.
