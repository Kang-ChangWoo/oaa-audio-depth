# Results index

Use the selected run keys for benchmark tables. Real-recording predictions and audits document what the models produced. The controlled-capture checks and rotation reports establish the limits of those observations.

| File or directory | What it backs | Storage |
| --- | --- | --- |
| [`comparison/compare.json`](comparison/compare.json) | Replica off3 test metrics from `eval.py`. Cite the selected `*_fin` entries for the main comparison, with protocol from `fin_summary.json`. | Tracked in the repo |
| [`comparison_mp3d/compare.json`](comparison_mp3d/compare.json) | Matterport3D test metrics from `eval.py`. Use the selected rows and legacy-key mapping in [FIN_SELECTION.md](comparison_mp3d/FIN_SELECTION.md). | Tracked in the repo |
| [`comparison/fin_summary.json`](comparison/fin_summary.json) | Replica final seed selection, GPU and precision, split and sample counts, and the August 19 remeasurement from selected checkpoints. | Tracked in the repo |
| `comparison_0820/micgain_eval/compare.json` | OAA-AFM observation-count scaling on the dedicated mic-gain split. Cite only the scored keys in this file, with two ear channels per binaural heading. Partial-run measurements have a separate comparison file. | Local checkout, Git-ignored |
| [`cw_realdata/results/{room,corner,hall}/`](cw_realdata/results/) | Earlier qualitative zero-shot panoramas and horizon plots from Replica- and MP3D-trained models. OAA here is campaign AFM. | Tracked in the repo |
| [`cw_realdata/results/audit/`](cw_realdata/results/audit/) | Real versus simulated input diagnostics and preprocessing probes. | Tracked core artifacts plus local follow-up outputs |
| [`cw_realdata/results/paper/`](cw_realdata/results/paper/) and `cw_realdata/results/corner_new/` | Qualitative comparisons using paper checkpoints, including preprocessing and the later corner re-recording and rotation averaging. | Original room/corner/hall paper grids tracked in the repo; corner re-recording outputs local to the checkout |
| `cw_realdata/results_main/`, `results_main2/`, `results_main3/`, `results_main3_44res/`, `results_main4/` under `cw_realdata/` | Capture iterations, spectral and direct-arrival probes, and predictions used in the earlier rotation tests. | Local checkout, untracked |
| `cw_realdata/results_main5/` | Paired predicted panoramas that feed the latest rotation and retest oracles. | Local checkout, untracked |
| `cw_realdata/results_norm/` | Exploratory normalized-input prediction variants. | Local checkout, untracked |
| `<node-local results dir>/augcapture_ft_*/score/<run>/*__last.json`, `score_heldout1080/`, `score/aggregate_cycle16.json` | Cycle-16 seed study scores (yaw-stratified 120 subset, `last.pth`) and the single held-out clean pass; the paper checkpoint and prior on the same manifests live in `<node-local results dir>/simgap_oracle_20261203/yawstrat/` (`yawstrat_bat/` for BatVision). | Node-local, untracked; numbers quoted in `experiments/augcapture_ft_20261204/README.md` |
| `<node-local results dir>` for [real-data experiments](experiments/README.md) | Cycle reports, rotation and retest scores, capture checks, and simulation oracles behind the capture-bottleneck verdict. | Node-local storage, outside the checkout |

**Comparison rule ([CLAUDE.md](CLAUDE.md), §5).** Keep non-selected seeds in `comparison/nonselected/` and superseded runs in `comparison/deprecated/` out of current tables.
