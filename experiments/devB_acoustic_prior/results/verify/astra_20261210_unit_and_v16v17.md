# Independent verification of Replica depth and full-pair SSL results

## Claim 1 — CONFIRMED with high confidence

Read the stored value `d` as cubemap face Z-depth. For a unit viewing ray `u` in cube-axis coordinates, recover range as `d / max(abs(u))`. The loader documents metres in `data_0422.py:7`. The geometry test independently verifies the projection convention and is insensitive to absolute scale.

I sampled eight panoramas without replacement from each of the 18 Replica scenes, using only elevations within ±22.5°. In 4,152 fixed-grid patches, I fit an arbitrary plane on alternating grid points and scored it on the held-out points. A plane obeys `1/range = b · u`. The score was median absolute relative inverse-range error, aggregated first within patches, then within panoramas. All three readings used identical pixels, valid-depth masks and fits.

| Depth reading | Median panorama error | Panoramas favoring axis-aligned Z | Scene medians favoring axis-aligned Z |
|---|---:|---:|---:|
| Axis-aligned cubemap Z | 2.417% | — | — |
| Ray range | 2.770% | 128/144 | 18/18 |
| Cubemap Z with axes rotated 45° | 2.697% | 118/144 | 16/18 |

## Claim 2 — CONFIRMED for the paired measurements, UNCERTAIN for the general conclusions

All five pairs had the same 1,200 unique image IDs in the same order (0–1199). Values are metres. Positive Δ means the treatment lowered MAE. The 95% percentile intervals use 5,000 paired image resamples and describe uncertainty across images for these fixed checkpoints.

| Warmup | Base → treatment | Base MAE | Treatment MAE | Δ (base − treatment) | Paired 95% CI |
|---|---|---:|---:|---:|---:|
| 4 | Scratch → SSL, seed 0 | 0.237600 | 0.246241 | −0.008642 | [−0.010669, −0.006758] |
| 4 | Scratch → SSL, seed 1 | 0.251421 | 0.238835 | +0.012586 | [+0.009677, +0.015380] |
| 4 | Scratch seed 0 → seed 1 | 0.237600 | 0.251421 | −0.013822 | [−0.015664, −0.011901] |
| 8 | Scratch → SSL, seed 1 | 0.315615 | 0.239368 | +0.076247 | [+0.071525, +0.080998] |
| 8 | Scratch → SSL, seed 0 | 0.250438 | 0.239865 | +0.010573 | [+0.008517, +0.012686] |

The warmup-4 seed-1 difference rounds to **+0.0126 m**, versus the reported +0.0125 m. The other four match to four decimal places.

**(a) UNCERTAIN.** At warmup 4 the effect changes sign, both magnitudes are below the 0.013822 m scratch gap, and each fixed-seed image interval excludes zero. The weakest step is using one scratch-seed gap as an equivalence margin to infer “no effect” from two seeds with inconsistent directions.

**(b) UNCERTAIN.** At warmup 8 both seeds improved, the seed-0 gain was below the 0.065177 m scratch gap, and these data alone leave the accuracy gain across future seeds unresolved. The weakest step is calling stability established from the observed reduction in the two-seed gap (0.065177 m scratch, 0.000497 m SSL), because each arm supplies only one such gap.

The warmup-8 seed-0 scratch control comes from `geoF_ctrl_det_s0`. Its manifest confirms full pairs, warmup 8, seed 0 and deterministic training, and records a different Git revision from its SSL counterpart (`0db2ca4` versus `b7e7f3d`).

<details>
<summary>CPU commands and exact input paths</summary>

```bash
cd <devB checkout>
source env.local.sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/opt/conda/envs/shared_audio/bin/python - <<'PY'
from pathlib import Path
import os
import numpy as np

rng = np.random.default_rng(421)
patches = []
for top in (192, 256):
    for left in range(0, 1024, 64):
        i, j = np.indices((16, 16)).reshape(2, -1)
        row, col = top + 4*i + 2, left + 4*j + 2
        el = np.pi*(0.5 - (row+0.5)/512)
        az = 2*np.pi*(col+0.5)/1024
        u = np.column_stack((np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)))
        q0 = np.max(abs(u), axis=1)
        q45 = np.cos(el)*np.maximum(abs(np.cos(az-np.pi/4)), abs(np.sin(az-np.pi/4)))
        patches.append((row, col, u, (np.ones_like(el), q0, q45), (i+j)%2 == 0))

all_scores = []
counts = []
for folder in sorted(Path(os.environ["REPLICA_ROOT"]).glob("*/erp_depth")):
    files = sorted(folder.glob("erp_depth_*.npy"))
    scene = []
    for k in rng.choice(len(files), 8, replace=False):
        depth = np.load(files[k], mmap_mode="r")
        assert depth.shape == (512, 1024)
        scores = []
        for row, col, u, factors, even in patches:
            d = depth[row, col]
            valid = np.isfinite(d) & (d > 0)
            train, test = valid & even, valid & ~even
            if min(train.sum(), test.sum()) < 96:
                continue
            errors = []
            for q in factors:
                inv_range = q[valid]/d[valid]
                fit = np.linalg.lstsq(u[train], inv_range[even[valid]], rcond=None)[0]
                errors.append(np.median(abs((u[test] @ fit)*d[test]/q[test] - 1)))
            scores.append(errors)
        counts.append(len(scores))
        scene.append(np.median(scores, axis=0))
    all_scores.append(scene)
    print(folder.parent.name, np.round(100*np.median(scene,axis=0), 4))
a = np.array(all_scores)
print("total patches", sum(counts), "range", min(counts), max(counts))
print("median percent", 100*np.median(a,axis=(0,1)))
for m in (0, 2):
    print("wins over", m, (a[:,:,1] < a[:,:,m]).sum(), "scene wins",
          (np.median(a[:,:,1],axis=1) < np.median(a[:,:,m],axis=1)).sum())
PY

/opt/conda/envs/shared_audio/bin/python - <<'PY'
from pathlib import Path
import json
import numpy as np

root = Path("runs")
geo = Path("A:comparison_geoprior/geoF_ctrl_det_s0")
s0,s1,t0,t1,ws1,wt0,wt1 = [root/("devB_"+x) for x in (
    "S_p100_s0","S_p100_s1","B1v2a_p100_s0","B1v2a_p100_s1",
    "S_wu8_p100_s1","B1v2a_wu8_p100_s0","B1v2a_wu8_p100_s1")]
for base,treat in ((s0,t0),(s1,t1),(s0,s1),(ws1,wt1),(geo,wt0),(geo,ws1),(wt0,wt1)):
    a,b = [json.loads((p/"perimage_test_best.json").read_text()) for p in (base,treat)]
    assert a["idx"] == b["idx"] == list(range(1200))
    v,w = [np.asarray(j["per_image_mae_m"], dtype=float) for j in (a,b)]
    d = v-w
    assert v.shape == w.shape == (1200,) and np.isfinite(d).all()
    rng = np.random.default_rng(20261210)
    means = np.concatenate([d[rng.integers(1200, size=(100,1200))].mean(axis=1) for _ in range(50)])
    print(base.name, treat.name, *(f"{x:.7f}" for x in (v.mean(),w.mean(),d.mean(),*np.quantile(means,[.025,.975]))))
PY
```

</details>
