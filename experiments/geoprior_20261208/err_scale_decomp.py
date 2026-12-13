"""At which angular scale does a trained model's depth error arise?  (diagnostic, eval only)

For each image and each cell size s (pixels of the 256x512 ERP map; 512 px = 360 deg azimuth):
  mean_err(s) = |mean of pred in the cell - mean of GT in the cell|   -> is the average range of
                that direction right?
  w1(s)       = mean |sorted pred - sorted GT| inside the cell          -> are the right ranges present
                in that direction, wherever they sit inside it?
Both are averaged over cells with the cos-latitude x valid-mask weight, then over images.
At s = 1 px both equal the table MAE. At the whole image, w1 is the error of the direction-free range
distribution. The gap  MAE - w1(s)  is the part of the error that is pure ARRANGEMENT inside cells of
size s (right ranges, wrong place); w1(whole image) is the part that is wrong RANGE content.

  DATA_MODULE=data_0422 CUDA_VISIBLE_DEVICES=<n> python experiments/geoprior_20261208/err_scale_decomp.py \
      comparison/oaa_r8_fin [--split val] [--ckpt best]
"""
import os, sys, json, argparse
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from core.data import get_data_module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _inp import prepare, load as load_run
from core.metrics import cos_lat

CELLS = [(1, 1), (16, 16), (32, 32), (64, 64), (128, 128), (256, 128), (256, 256), (256, 512)]


def cells(x, ch, cw):
    B, _, H, W = x.shape
    return x.view(B, H // ch, ch, W // cw, cw).permute(0, 1, 3, 2, 4).reshape(B, -1, ch * cw)


class ScaleAccumulator:
    def __init__(self):
        self.acc = {f"{ch}x{cw}": {"mean_err": [], "w1": []} for ch, cw in CELLS}
        self.scene_bias = []

    def update(self, P, G, m, w):
        for ch, cw in CELLS:
            p, g, ww, mm = cells(P, ch, cw), cells(G, ch, cw), cells(w, ch, cw), cells(m, ch, cw)
            cwt = ww.sum(-1)                                   # weight of the cell
            me = ((p * ww).sum(-1) - (g * ww).sum(-1)).abs() / cwt.clamp_min(1e-8)
            big = 1e6                                          # invalid pixels sort to the end of both
            ps = torch.where(mm > 0, p, torch.full_like(p, big)).sort(-1)[0]
            gs = torch.where(mm > 0, g, torch.full_like(g, big)).sort(-1)[0]
            nv = mm.sum(-1); k = torch.arange(p.shape[-1], device=P.device).view(1, 1, -1) < nv.unsqueeze(-1)
            w1 = ((ps - gs).abs() * k).sum(-1) / nv.clamp_min(1)
            tot = cwt.sum(-1).clamp_min(1e-8)
            self.acc[f"{ch}x{cw}"]["mean_err"] += ((me * cwt).sum(-1) / tot).tolist()
            self.acc[f"{ch}x{cw}"]["w1"] += ((w1 * cwt).sum(-1) / tot).tolist()
        self.scene_bias += (((P - G) * w).flatten(1).sum(1) / w.flatten(1).sum(1)).tolist()

    def result(self):
        n = len(self.scene_bias)
        return {"n": n, "note": "w1 uses unweighted pixels inside a cell; cells are weighted by cos-latitude x mask",
                "signed_bias_m_mean": sum(self.scene_bias) / n,
                "abs_bias_m_mean": sum(abs(v) for v in self.scene_bias) / n,
                "by_cell_px": {k: {q: sum(v[q]) / n for q in v} for k, v in self.acc.items()}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--split", default="val")
    ap.add_argument("--ckpt", default="best"); ap.add_argument("--out", default=None)
    a = ap.parse_args(); dev = "cuda"; DM = get_data_module()
    model, dmode, nch, kind, poses, ck = load_run(a.run, DM, a.ckpt, dev); md = ck["args"].get("max_depth", 10.0)
    inp = prepare(DM, ck["args"])
    ld = DM.loader(a.split, int(os.environ.get("EVAL_BS", 4)), False, 5, dmode)
    acc = ScaleAccumulator()
    with torch.no_grad():
        for b in ld:
            x = inp(b, nch, dmode, dev)
            with torch.autocast(dev, dtype=torch.bfloat16):
                P = (model(x, view_poses=poses) if poses is not None else model(x)).float() * md
            G = b["depth"].to(dev) * md; m = b["mask"].to(dev)
            w = cos_lat(P.shape[-2], dev).view(1, 1, -1, 1) * m
            acc.update(P, G, m, w)
    res = {"run": a.run, "split": a.split, "ckpt": a.ckpt, **acc.result()}
    print(json.dumps(res, indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
