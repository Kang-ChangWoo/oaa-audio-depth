#!/usr/bin/env python3
"""Scout check for candidate C1 (rotation / C4 equivariance over headings), eval only.

Each Replica position has 4 samples (front = yaw 0/90/180/270 of the same group); their inputs are
the same 8 recordings in cyclically permuted order and their depth panoramas are 90-degree rolls of
each other. A C4-equivariant model would predict exactly rolled panoramas. This script measures, for
an existing checkpoint:
  (a) equivariance error: mean |pred_k rolled into frame 0 - pred_0| (m, cos-lat weighted)
  (b) C4 test-time averaging: for each sample, average its prediction with the other three group
      members' predictions rolled into its frame; per-image MAE before / after (paired).
The roll direction and size are verified on the GROUND TRUTH first (GT_k rolled must equal GT_0).
Reading registered before running: TTA gain >= 0.014 m (the deterministic run-to-run floor) on both
checkpoints -> equivariance is an untapped lever, an equivariant architecture is worth a run;
gain < floor -> the model is already (near-)equivariant through the C4 augmentation the data index
provides; C1 closed.

  DATA_MODULE=data_0422 python experiments/devB_acoustic_prior/scout_c4_tta.py RUN [RUN ...] [--device cpu]
"""
import os, sys, json, argparse
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from core.data import get_data_module
from core.ckpt import load_run
from core.metrics import cos_lat

ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--split", default="test"); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
DM = get_data_module(); dev = a.device
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 16)))
for rd in a.runs:
    model, dmode, nch, kind, poses, ck = load_run(rd, DM, a.ckpt, dev)
    md = ck["args"].get("max_depth", 10.0)
    ds = DM.RotSet(a.split, dmode); samples = ds.samples
    groups = {}
    for i, (sc, st) in enumerate(samples): groups.setdefault((sc, st // 4), {})[st % 4] = i
    groups = [g for g in groups.values() if len(g) == 4]
    preds, gts, masks = {}, {}, {}
    with torch.no_grad():
        for g in groups:
            for k in range(4):
                it = ds[g[k]]; x = it["spec"][None, :nch].to(dev)
                if dev == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        P = model(x, view_poses=poses).float()
                else:
                    P = model(x, view_poses=poses).float()
                preds[g[k]] = P[0, 0].cpu() * md; gts[g[k]] = it["depth"][0] * md; masks[g[k]] = it["mask"][0]
    Wd = next(iter(gts.values())).shape[-1]; q = Wd // 4
    # verify roll direction on GT
    best = None
    for sgn in (1, -1):
        e = sum(float((torch.roll(gts[g[k]], sgn * k * q, -1) - gts[g[0]]).abs().mean()) for g in groups[:20] for k in (1, 2, 3))
        if best is None or e < best[0]: best = (e, sgn)
    sgn = best[1]
    wl = cos_lat(next(iter(gts.values())).shape[-2], "cpu").view(-1, 1)
    def mae(P, G, M):
        w = wl * M; return float(((P - G).abs() * w).sum() / w.sum().clamp_min(1e-6))
    single, tta, eqerr = [], [], []
    for g in groups:
        for j in range(4):
            Pj = preds[g[j]]
            rolled = [torch.roll(preds[g[k]], sgn * (k - j) * q, -1) for k in range(4)]
            Pt = torch.stack(rolled).mean(0)
            single.append(mae(Pj, gts[g[j]], masks[g[j]])); tta.append(mae(Pt, gts[g[j]], masks[g[j]]))
            eqerr.append(float(torch.stack([(r - Pj).abs() for k, r in enumerate(rolled) if k != j]).mean()))
    import numpy as np
    d = np.array(single) - np.array(tta); rng = np.random.RandomState(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    out = {"run": rd, "ckpt": a.ckpt, "split": a.split, "n": len(single), "gt_roll_check_err_m": best[0] / 60, "roll_sign": sgn,
           "mae_single_m": float(np.mean(single)), "mae_c4_tta_m": float(np.mean(tta)), "tta_gain_m": float(d.mean()),
           "tta_gain_ci95_m": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "equivariance_err_m": float(np.mean(eqerr))}
    json.dump(out, open(os.path.join(rd, f"c4tta_{a.split}_{a.ckpt}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "run"}), flush=True)
