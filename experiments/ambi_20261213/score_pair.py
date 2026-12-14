"""Score a registered A/B pair from validation-selected best checkpoints."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "geoprior_20261208")]
if os.environ.get("SCORE_DEVICE") == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from core.ckpt import build
from core.metrics import cos_lat
from _inp import prepare
from err_scale_decomp import ScaleAccumulator
from paired_ci import compare
from score_perimage import per_image_mae

RESULTS = HERE / "results"
EVAL_IMAGES = 1200


@torch.inference_mode()
def score_split(model, dm, mode, nch, poses, args, split, device):
    inp = prepare(dm, args)
    ld = dm.loader(split, int(os.environ.get("EVAL_BS", "4")), False,
                   int(os.environ.get("EVAL_NW", "5")), mode)
    if len(ld.dataset) != EVAL_IMAGES or len({scene for scene, _ in ld.dataset.samples}) != 3:
        raise RuntimeError(f"expected the full Replica off3 {split} split")
    md = args.get("max_depth", 10.0)
    wlat = cos_lat(dm.H, device).view(1, 1, -1, 1)
    lat = ((torch.arange(dm.H, device=device) + 0.5) * (180 / dm.H) - 90).abs().view(1, 1, -1, 1)
    bands = {"abs_lat_lt_30": lat < 30, "abs_lat_30_to_60": (lat >= 30) & (lat <= 60),
             "abs_lat_gt_60": lat > 60}
    ids, per = [], []
    elev = {name: [] for name in bands}
    scale = ScaleAccumulator() if split == "val" else None
    target_hashes = {key: hashlib.sha256() for key in ("depth", "mask")}
    for b in ld:
        ids.extend(b["idx"].tolist())
        for key, digest in target_hashes.items():
            digest.update(memoryview(b[key].contiguous().numpy()).cast("B"))
        x = inp(b, nch, mode, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(x, view_poses=poses).float() * md
        if not torch.isfinite(pred).all():
            raise RuntimeError(f"nonfinite predictions on {split} starting at index {b['idx'][0]}")
        gt, mask = b["depth"].to(device) * md, b["mask"].to(device)
        w = wlat * mask
        err = (pred - gt).abs()
        per.extend(per_image_mae(err, w).tolist())
        for name, rows in bands.items():
            weight = w * rows
            valid = weight.flatten(1).sum(1) > 0
            elev[name].extend(per_image_mae(err, weight)[valid].tolist())
        if scale is not None:
            scale.update(pred, gt, mask, w)
    if ids != list(range(EVAL_IMAGES)):
        raise RuntimeError(f"unexpected sample index order in {split}")
    out = {"split": split, "n": len(per), "idx": ids, "per_image_mae_m": per, "mae_m": sum(per) / len(per),
           "target_sha256": {key: digest.hexdigest() for key, digest in target_hashes.items()},
           "elevation_mae_m": {name: {"n": len(v), "mae_m": sum(v) / len(v) if v else None}
                               for name, v in elev.items()}}
    if scale is not None:
        decomposition = scale.result()
        cells = decomposition["by_cell_px"]
        decomposition["placement_11_to_90_deg_m"] = cells["16x16"]["w1"] - cells["128x128"]["w1"]
        out["angular_scale"] = decomposition
    return out, ld.dataset.samples


def score_run(run_dir, device):
    if not (run_dir / "train_done.json").is_file():
        raise FileNotFoundError(f"{run_dir} has no train_done.json")
    ckpt_path = run_dir / "best.pth"
    with ckpt_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        ck = torch.load(handle, map_location="cpu", weights_only=False)
    args = ck["args"]
    module = args.get("data_module")
    if module not in ("data_0422", "data_ambi", "data_ssyn"):
        raise ValueError(f"{run_dir.name}: unsupported data module {module!r}")
    if module == "data_ambi":
        os.environ.update(AMBI_ORDER=str(args["ambi_order"]), AMBI_HORIZ=str(args["ambi_horiz"]))
    dm = importlib.import_module(module)
    model, mode, nch, kind, poses = build(args, dm)
    if kind != "spec" or args.get("pair_feat") != "stackall" or args.get("max_depth") != dm.MAX_DEPTH:
        raise ValueError(f"{run_dir.name}: expected a registered stackall depth model")
    model.load_state_dict(ck["state_dict"])
    del ck
    model.to(device).eval()
    result = {"run": run_dir.name, "data_module": module, "data_mode": mode, "checkpoint": ckpt_path.name,
              "checkpoint_sha256": digest, "splits": {}}
    samples = {}
    for split in ("test", "val"):
        result["splits"][split], samples[split] = score_split(model, dm, mode, nch, poses, args, split, device)
        print(f"{run_dir.name} {split}: {result['splits'][split]['mae_m']:.6f} m", flush=True)
    return result, samples


def main():
    names = sys.argv[1:]
    if len(names) != 2 or not all(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in (".", "..") for name in names):
        raise SystemExit("usage: score_pair.py <runA> <runB> (run names under OUT_DIR)")
    root = Path(os.environ["OUT_DIR"])
    device = os.environ.get("SCORE_DEVICE", "cuda")
    a, samples_a = score_run(root / names[0], device)
    b, samples_b = score_run(root / names[1], device)
    comparison = {}
    for split in ("test", "val"):
        x, y = a["splits"][split], b["splits"][split]
        if samples_a[split] != samples_b[split] or x["idx"] != y["idx"] or x["target_sha256"] != y["target_sha256"]:
            raise RuntimeError(f"{split} sample order, depth or masks differ between runs")
        pair = compare(x, y, samples=samples_a[split] if split == "test" else None)
        pair.pop("go_bar")  # the Geoprior Phase A criterion does not apply to this experiment
        comparison[split] = pair
    val_a, val_b = (run["splits"]["val"]["angular_scale"]["placement_11_to_90_deg_m"] for run in (a, b))
    comparison["val"]["placement_11_to_90_deg_diff_m"] = val_a - val_b
    report = {"runA": a, "runB": b, "device": device, "split_policy": "off3",
              "difference": "runA minus runB (positive favours runB)", "bootstrap_draws": 10000,
              "bootstrap_seed": 0, "comparison": comparison}
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest = RESULTS / f"pair_{names[0]}__{names[1]}.json"
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=RESULTS, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(dest)


if __name__ == "__main__":
    main()
