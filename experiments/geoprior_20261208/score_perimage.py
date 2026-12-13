"""Per-image test MAE for one or more runs -> <run>/perimage_<split>_<ckpt>.json.

Metric = the table metric (core.metrics conventions): per image, cos-latitude x valid-mask weighted
mean |pred - gt| in metres; the run MAE is the mean over images. Order = data-module test order, so
files from different runs are paired by index (paired_ci.py checks n and the sample ids).

  DATA_MODULE=data_0422 EVAL_BS=8 CUDA_VISIBLE_DEVICES=<n> python \
      experiments/geoprior_20261208/score_perimage.py comparison_geoprior/geoA_a1_p01_det_s0 [...] \
      [--ckpt best] [--split test]
"""
import os, sys, json, argparse

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO); os.chdir(REPO)
if os.environ.get("SCORE_DEVICE", "cuda") == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""      # a pin-memory DataLoader opens a CUDA context even for CPU scoring
import torch
from core.data import get_data_module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _inp import prepare, load as load_run
from core.metrics import cos_lat


def per_image_mae(err, weight):
    return (err * weight).flatten(1).sum(1) / weight.flatten(1).sum(1).clamp_min(1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()
    DM = get_data_module()
    bs = int(os.environ.get("EVAL_BS", 8))
    dev = os.environ.get("SCORE_DEVICE", "cuda")     # "cpu" = float32, for analysis when no card is free (not for table numbers)
    for rd in a.runs:
        model, dmode, nch, kind, poses, ck = load_run(rd, DM, a.ckpt, dev)
        md = ck["args"].get("max_depth", 10.0)
        inp = prepare(DM, ck["args"])
        ld = DM.loader(a.split, bs, False, 5, dmode)
        per, ids = [], []
        with torch.no_grad():
            for b in ld:
                x = inp(b, nch, dmode, dev)
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    P = (model(x, view_poses=poses) if poses is not None else model(x)).float() * md
                w = cos_lat(P.shape[-2], dev).view(1, 1, -1, 1) * b["mask"].to(dev)
                err = (P - b["depth"].to(dev) * md).abs()
                per += per_image_mae(err, w).tolist()
                ids += [int(i) for i in b["idx"]]
        out = {"run": rd, "ckpt": a.ckpt, "split": a.split, "n": len(per),
               "mae_m": sum(per) / len(per), "idx": ids, "per_image_mae_m": per,
               "data_module": os.environ.get("DATA_MODULE"), "device": dev}
        dst = os.path.join(rd, f"perimage_{a.split}_{a.ckpt}{'' if dev == 'cuda' else '_' + dev}.json")
        json.dump(out, open(dst, "w"))
        print(f"{rd}: n={len(per)} MAE={out['mae_m']:.4f} m -> {dst}", flush=True)
        del model


if __name__ == "__main__":
    main()
