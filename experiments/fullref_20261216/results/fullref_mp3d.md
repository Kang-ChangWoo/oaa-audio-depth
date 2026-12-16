WIN: 1 | Full-reference MP3D skill recomputed | src: results/fullref_mp3d.json

# MP3D test skill over the full train-mean depth map

The OAA gate passed. The recomputed low- and high-band skills were 0.486058 and 0.027505, within 0.002 of the draft's 0.486 and 0.028.

The pixelwise train mean uses all 28,800 training panoramas. Skill pools cosine-latitude-weighted squared-error energies over 3,600 test panoramas. The original row-3 band-energy archives supply model and wrong-position errors. The column archives supply scene order and per-image MAE cross-checks.

| MP3D test, 8 channels[^archived] | Run | Orders 0–3 | Orders ≥4 | Gap ≥0.10 | Verdict |
|---|---|---:|---:|---:|---|
| OAA | `oaa_r8_fin` | 0.486 | 0.028 | 9/9 scenes | Pass |
| EchoDiffusion | `eco_r8` | 0.478 | 0.029 | 9/9 scenes | Pass |
| BatVision | `bat_r8_fin` | 0.372 | -0.001 | 9/9 scenes | Pass |
| ViT | `vit_r8_fin` | 0.328 | 0.007 | 9/9 scenes | Pass |
| ResNet | `rn_r8_fin` | 0.257 | -0.020 | 9/9 scenes | Pass |
| EchoScan | `es_r8_fin` | 0.212 | 0.007 | 9/9 scenes | Pass |
| OAA wrong-position control | `oaa_r8_fin` | -0.221 | -0.041 | 1/9 scenes | Fail |

6 of 6 selected models meet the draft criterion. The wrong-position control fails the registered S2 criterion.

No verdict changes.

[^archived]: Archived-reference low / high skill (every eighth training panorama, all at heading index zero) was OAA 0.487 / 0.028, EchoDiffusion 0.479 / 0.029, BatVision 0.373 / -0.001, ViT 0.329 / 0.008, ResNet 0.258 / -0.019, EchoScan 0.213 / 0.008, OAA wrong-position control -0.219 / -0.041.
