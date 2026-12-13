"""Layout prior fed by the audio model's own prediction, scored like the audio model.

Registered in PREREG_audio_layout_prior_20261213.md (read that first). For each run directory:
  A  = the audio model's 256x512 prediction (score_perimage.py path, same autocast)
  O  = yaw-aligned kNN-8 prior with the 24 sector means taken from the held-out GT depth (oracle)
  P  = the same prior with the 24 sector means taken from A (no GT depth, no GT mask at inference)
All three are scored on the same 256x512 grid with the table metric (per image, cos-latitude x valid
mask weighted MAE in metres, mean over images) on the Replica off3 val split from the original files.

  DATA_MODULE=data_0422 CUDA_VISIBLE_DEVICES=<n> OPENBLAS_NUM_THREADS=8 python \
      experiments/geoprior_20261208/layout_prior_audio_check.py RUN_DIR [RUN_DIR ...]
"""
import argparse, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE)); os.chdir(REPO)
import numpy as np
import torch
from torch.nn import functional as F
import layout_prior_check as prior
from _inp import prepare, load as load_run
from core.data import get_data_module
from core.metrics import cos_lat

# POSTHOC_GT_MASK=1 (added after the registered result, 2026-12-13): the predicted map's sector means use the
# GT validity mask (still no GT depth). Diagnostic only; written to a separate file.
POSTHOC = os.environ.get("POSTHOC_GT_MASK") == "1"
OUTPUT = HERE / "results" / ("layout_prior_audio_check_val_posthoc_gtmask.json" if POSTHOC else "layout_prior_audio_check_val.json")
N_BOOT = 10000
# Sanity gates of PREREG_audio_layout_prior_20261213.md, enforced (review 2026-12-13 22:07): statistic = the MEAN
# over val images, tolerance 0.001 m, both as registered. A failed gate writes <name>_INVALID.json and exits 3.
GATE_TOL_M = 0.001
ORACLE_64x128_ARCHIVED_M = 0.265060      # results/layout_prior_check_val.json, d_knn_aligned


def archived_audio(run_dir):
    """Archived per-image val scores of a run (run directory first, then the copy kept in results/)."""
    for path in (Path(run_dir) / "perimage_val_best.json",
                 HERE / "results" / f"{Path(run_dir).name}__perimage_val_best.json"):
        if path.exists():
            d = json.load(open(path))
            if d.get("split") == "val" and d.get("ckpt") == "best":
                return np.asarray(d["per_image_mae_m"], dtype=np.float64)
    return None


def mean_gate(what, now_m, archived_m):
    """Registered gate: |mean now - mean archived| <= 0.001 m. A missing archive fails the gate."""
    diff = None if archived_m is None else abs(float(now_m) - float(archived_m))
    return {"what": what, "statistic": "absolute difference of the mean over val images, metres",
            "now_m": float(now_m), "archived_m": None if archived_m is None else float(archived_m),
            "abs_diff_m": diff, "tolerance_m": GATE_TOL_M, "passed": bool(diff is not None and diff <= GATE_TOL_M)}


def audio_gate(run_dir, per_image_now):
    arch = archived_audio(run_dir)
    gate = mean_gate(f"audio model {Path(run_dir).name} reproduces its archived val score",
                     np.mean(per_image_now), None if arch is None else arch.mean())
    # Reference only, not the gate: largest single-image difference.
    same = arch is not None and len(arch) == len(per_image_now)
    gate["reference_max_abs_per_image_diff_m"] = float(np.abs(np.asarray(per_image_now) - arch).max()) if same else None
    return gate


def finish(out, gates, path):
    """Write the result with its gate verdict. Any failed gate: INVALID file name, exit code 3."""
    ok = bool(gates) and all(g["passed"] for g in gates)
    out = {"status": "VALID" if ok else "INVALID (a registered sanity gate failed; no number below may be used)",
           "gates": gates, **out}
    if not ok:
        path = path.with_name(path.stem + "_INVALID.json")
    path.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    if not ok:
        failed = [g["what"] for g in gates if not g["passed"]] or ["no gate was evaluated"]
        print(f"INVALID: gate failed ({'; '.join(failed)}) -> {path}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    return out


def pool(depth, mask):
    """(N,1,H,W) -> mask-averaged (N,64,128) maps and coverage, as layout_prior_check.load_maps."""
    size = (prior.HEIGHT, prior.WIDTH)
    d = F.interpolate(depth * mask, size=size, mode="area")[:, 0].numpy()
    c = F.interpolate(mask, size=size, mode="area")[:, 0].numpy()
    return np.divide(d, c, out=np.zeros_like(d), where=c > 0), c


@torch.no_grad()
def predict(run_dir, DM, dev):
    model, dmode, nch, kind, poses, ck = load_run(run_dir, DM, "best", dev)
    inp = prepare(DM, ck["args"])
    loader = DM.loader("val", int(os.environ.get("EVAL_BS", 8)), False, 5, dmode)
    preds, depths, masks, ids = [], [], [], []
    for b in loader:
        x = inp(b, nch, dmode, dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            p = (model(x, view_poses=poses) if poses is not None else model(x)).float()
        preds.append(p.cpu()); depths.append(b["depth"]); masks.append(b["mask"])
        ids += [int(i) for i in b["idx"]]
    del model
    return torch.cat(preds), torch.cat(depths), torch.cat(masks), ids, float(ck["args"].get("max_depth", 10.0))


def native_mae(pred, depth, mask, md):
    """Table metric on the native grid. pred/depth/mask: (N,1,H,W), normalised depth."""
    w = cos_lat(pred.shape[-2], "cpu").view(1, 1, -1, 1) * mask
    err = (pred - depth).abs() * md
    return ((err * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-6)).double().numpy()


def upsample(coarse, h, w):
    t = torch.from_numpy(coarse)[:, None]
    return t.repeat_interleave(h // prior.HEIGHT, dim=2).repeat_interleave(w // prior.WIDTH, dim=3)


def boot(diff, rng):
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return {"mean": float(diff.mean()), "ci95": [float(lo), float(hi)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    if os.environ.get("DATA_MODULE") != "data_0422" or os.environ.get("R0422_SPLIT", "off3") != "off3":
        raise SystemExit("Source env.local.sh and set DATA_MODULE=data_0422 for the off3 split.")
    dev = "cuda"
    DM = get_data_module()
    train, val = DM._Base("train", "r8"), DM._Base("val", "r8")
    scenes = np.array([s for s, _ in val.samples])
    if len(train) != 4800 or len(val) != 1200 or {s for s, _ in train.samples} & set(scenes):
        raise ValueError("Expected the complete scene-disjoint Replica off3 train and val splits")

    runs = {}
    gt = None
    for rd in a.runs:
        pred, depth, mask, ids, md = predict(rd, DM, dev)
        if ids != list(range(len(val))) or pred.shape != depth.shape:
            raise ValueError("Unexpected val order or prediction shape")
        if gt is None:
            gt = (depth, mask, md)
        elif not (torch.equal(gt[0], depth) and torch.equal(gt[1], mask) and gt[2] == md):
            raise ValueError("Runs disagree on val targets")
        runs[rd] = pred
        print(f"Predicted {rd}", file=sys.stderr, flush=True)
    torch.cuda.empty_cache()
    depth, mask, md = gt
    if md != DM.MAX_DEPTH:
        raise ValueError("max_depth differs from the data module")
    H, W = depth.shape[-2:]

    train_depths, train_masks = prior.load_maps(train)
    lat = cos_lat(prior.HEIGHT, "cpu").numpy()[None, :, None]
    train_columns = prior.column_sums(train_depths, train_masks * lat)
    train_desc, _ = prior.descriptor(train_columns)
    template = prior.mean_map(train_depths, train_masks)

    def knn(desc):
        return prior.knn_predictions(train_depths, train_masks, template, train_columns, train_desc, desc)[1]

    val_depths, val_masks = pool(depth, mask)
    val_w = val_masks * lat
    gt_desc, _ = prior.descriptor(prior.column_sums(val_depths, val_w))
    print("kNN with GT descriptors (oracle)", file=sys.stderr, flush=True)
    oracle = knn(gt_desc)
    oracle_coarse = ((np.abs(oracle - val_depths) * val_w).sum(axis=(1, 2), dtype=np.float64)
                     * md / val_w.sum(axis=(1, 2), dtype=np.float64))
    O = native_mae(upsample(oracle, H, W), depth, mask, md)

    def by_scene(x):
        return {s: float(x[scenes == s].mean()) for s in sorted(set(scenes))}

    out = {
        "prereg": "experiments/geoprior_20261208/PREREG_audio_layout_prior_20261213.md",
        "dataset": "data_0422/off3/r8, original files", "split": "val",
        "n_train": len(train), "n_val": len(val), "grid_hw": [H, W],
        "metric": "per-image cos-latitude x valid-mask weighted MAE in metres on the native grid, mean over images",
        "prior": "d_knn_aligned (k 8, same eight neighbours yaw-shifted), predicted on 64x128 and repeated 4x4",
        "bootstrap": {"unit": "image", "n": N_BOOT, "seed": 0},
        "oracle_prior": {"mae_m_64x128": float(oracle_coarse.mean()), "mae_m": float(O.mean()),
                         "by_scene": by_scene(O), "per_image_mae_m": O.tolist()},
        "runs": {},
    }
    gates = [mean_gate("oracle kNN prior at 64x128 reproduces the archived score",
                       oracle_coarse.mean(), ORACLE_64x128_ARCHIVED_M)]
    ones = mask if POSTHOC else torch.ones_like(mask)
    out["valid_fraction_by_scene"] = by_scene(mask.flatten(1).mean(1).numpy())
    if POSTHOC:
        out["posthoc"] = "descriptor of the prediction uses the GT validity mask; not the registered comparison"
    for rd, pred in runs.items():
        A = native_mae(pred, depth, mask, md)
        gates.append(audio_gate(rd, A))
        # Inference-time descriptor: every pixel of the prediction counts, no GT validity mask.
        pred_c, cover = pool(pred, ones)
        pred_desc, _ = prior.descriptor(prior.column_sums(pred_c, cover * lat))
        print(f"kNN with descriptors from {rd}", file=sys.stderr, flush=True)
        P = native_mae(upsample(knn(pred_desc), H, W), depth, mask, md)
        rng = np.random.default_rng(0)
        out["runs"][rd] = {
            "audio": {"mae_m": float(A.mean()), "by_scene": by_scene(A), "per_image_mae_m": A.tolist()},
            "audio_fed_prior": {"mae_m": float(P.mean()), "by_scene": by_scene(P), "per_image_mae_m": P.tolist()},
            "descriptor_mae_m_pred_vs_gt": float(np.abs(pred_desc - gt_desc).mean() * md),
            "prior_minus_audio": {**boot(P - A, rng), "by_scene": by_scene(P - A)},
            "oracle_minus_audio": {**boot(O - A, rng), "by_scene": by_scene(O - A)},
            "prior_minus_oracle": {**boot(P - O, rng), "by_scene": by_scene(P - O)},
        }
    out = finish(out, gates, OUTPUT)
    brief = {"status": out["status"], "gates": gates,
             "oracle_prior": {k: out["oracle_prior"][k] for k in ("mae_m_64x128", "mae_m", "by_scene")}}
    for rd, r in out["runs"].items():
        brief[rd] = {k: ({kk: vv for kk, vv in v.items() if kk != "per_image_mae_m"} if isinstance(v, dict) else v)
                     for k, v in r.items()}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
