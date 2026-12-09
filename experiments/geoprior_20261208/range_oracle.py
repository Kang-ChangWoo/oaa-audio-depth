"""Headroom of fixing RANGE CONTENT only (diagnostic, eval only; uses GT, so an upper bound, never a result).
Keeps the model's own arrangement (the rank order of its predicted depths) and replaces the values by
the GT depth distribution of (a) the whole image, (b) each 90-degree azimuth sector: rank-preserving remap.
  DATA_MODULE=data_0422 CUDA_VISIBLE_DEVICES=<n> python experiments/geoprior_20261208/range_oracle.py comparison/oaa_r8_fin [--split val]
"""
import os, sys, json, argparse
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from core.data import get_data_module
from core.ckpt import load_run
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _inp import prepare
from core.metrics import cos_lat


def remap(P, G, m):            # (N,L): give the k-th smallest valid prediction the k-th smallest valid GT
    big = 1e6
    po = torch.where(m > 0, P, torch.full_like(P, big)).argsort(-1)
    gs = torch.where(m > 0, G, torch.full_like(G, big)).sort(-1)[0]
    return torch.zeros_like(P).scatter(-1, po, gs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--split", default="val"); ap.add_argument("--ckpt", default="best")
    a = ap.parse_args(); dev = "cuda"; DM = get_data_module()
    model, dmode, nch, kind, poses, ck = load_run(a.run, DM, a.ckpt, dev); md = ck["args"].get("max_depth", 10.0)
    inp = prepare(DM, ck["args"])
    ld = DM.loader(a.split, 4, False, 5, dmode); out = {"model": [], "range_fixed_image": [], "range_fixed_90deg": [], "scale_fixed": []}
    with torch.no_grad():
        for b in ld:
            x = inp(b, nch, dmode, dev)
            with torch.autocast(dev, dtype=torch.bfloat16):
                P = (model(x, view_poses=poses) if poses is not None else model(x)).float() * md
            G = b["depth"].to(dev) * md; m = b["mask"].to(dev); B, _, H, W = P.shape
            w = cos_lat(H, dev).view(1, 1, -1, 1) * m
            mae = lambda Q: ((Q - G).abs() * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-6)
            out["model"] += mae(P).tolist()
            out["range_fixed_image"] += mae(remap(P.flatten(1), G.flatten(1), m.flatten(1)).view_as(P)).tolist()
            sec = lambda t: t.view(B, H, 4, W // 4).permute(0, 2, 1, 3).reshape(B * 4, -1)
            R = remap(sec(P), sec(G), sec(m)).view(B, 4, H, W // 4).permute(0, 2, 1, 3).reshape(B, 1, H, W)
            out["range_fixed_90deg"] += mae(R).tolist()
            s = ((G * w).flatten(1).sum(1) / (P * w).flatten(1).sum(1).clamp_min(1e-6)).view(B, 1, 1, 1)
            out["scale_fixed"] += mae(P * s).tolist()
    print(json.dumps({"run": a.run, "split": a.split, "n": len(out["model"]), **{k: sum(v) / len(v) for k, v in out.items()}}))


if __name__ == "__main__":
    main()
