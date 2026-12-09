"""Stage 1 of the geometry-prior feasibility (HQ directive 2026-12-08, section 3).

Trains a depth autoencoder whose DECODER is architecturally identical to OAAv2Depth's
decoder (`up_stages` + `head`), so its weights can initialise the acoustic model's decoder
in train_geo.py (--geo-dec-init). The encoder is a small conv stack used only here.

Data: data_0422 train split DEPTH MAPS ONLY (scene-disjoint off3; the audio tensors are
loaded by the data module but ignored). No extra data beyond what every arm already sees,
so the prior costs no additional data access -- only the compute logged here.

Run:
  DATA_MODULE=data_0422 python experiments/geoprior_20261208/stage1_depth_ae.py \
      --run-name geo_ae_s0 --epochs 20 --batch-size 16 --out-dir comparison_geoprior
Writes <out>/<run>/geo_dec.pth = {"dec_state": <up_stages/head state>, "ae_val_mae_m", "args"}.
"""
import os, sys, json, math, time, argparse

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
import torch
import torch.nn as nn
from core.data import get_data_module
from core.metrics import cos_lat
from model.oaa import OAAv2Depth, _ResBlk


class DepthEncoder(nn.Module):
    """(B,1,256,512) depth/max_depth -> (B,C,16,32) latent grid (4 stride-2 stages)."""
    def __init__(self, C=256, ngf=64):
        super().__init__()
        chans = [ngf, ngf * 2, C, C]
        blocks, ci = [], 1
        for co in chans:
            blocks.append(_ResBlk(ci, co, down=True)); ci = co
        self.net = nn.Sequential(*blocks)

    def forward(self, d):
        return self.net(d)


def _mask_input(d, frac, gen=None, patch=16):
    """Zero `frac` of non-overlapping patch x patch tiles of a (B,1,H,W) depth map."""
    if frac <= 0:
        return d
    B, _, H, W = d.shape
    keep = (torch.rand(B, 1, H // patch, W // patch, device=d.device, generator=gen) >= frac).to(d.dtype)
    return d * keep.repeat_interleave(patch, 2).repeat_interleave(patch, 3)


def _scramble(d, m, patch, gen=None):
    """Control: permute the patch x patch tiles of each depth map (and its mask) independently per
    sample. Keeps every depth value and the within-tile surface, destroys the scene layout."""
    B, _, H, W = d.shape; h, w = H // patch, W // patch
    perm = torch.stack([torch.randperm(h * w, device=d.device, generator=gen) for _ in range(B)])

    def f(x):
        t = x.view(B, 1, h, patch, w, patch).permute(0, 2, 4, 1, 3, 5).reshape(B, h * w, patch * patch)
        t = torch.gather(t, 1, perm.unsqueeze(-1).expand(-1, -1, patch * patch))
        return t.view(B, h, w, 1, patch, patch).permute(0, 3, 1, 4, 2, 5).reshape(B, 1, H, W)
    return f(d), f(m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup-ep", type=float, default=2.0)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-depth", type=float, default=10.0)
    p.add_argument("--mask-frac", type=float, default=0.0,
                   help="fraction of latent tokens zeroed per step (masked AE regulariser; 0 = plain AE)")
    p.add_argument("--input-mask-frac", type=float, default=0.0,
                   help="V2: zero this fraction of 16x16 INPUT depth patches (standard MAE masking; the "
                        "encoder never sees them, so the decoder must complete geometry); 0 = off")
    p.add_argument("--scramble-patch", type=int, default=0,
                   help="control: train on depth maps whose NxN tiles are randomly permuted (no layout); 0 = off")
    p.add_argument("--out-dir", default="comparison_geoprior")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    DM = get_data_module()
    device = torch.device("cuda")
    rd = os.path.join(a.out_dir, a.run_name); os.makedirs(rd, exist_ok=True)

    # the full OAA model is built ONLY to take its decoder modules, guaranteeing identical
    # architecture + state_dict keys to what train_geo.py will load them into (r8 reference args)
    ref = OAAv2Depth(C=256, nviews=8, rounds=2, lh=16, lw=32, max_depth=a.max_depth)
    dec_up, dec_head = ref.up_stages, ref.head
    del ref
    enc = DepthEncoder(C=256).to(device)
    dec_up, dec_head = dec_up.to(device), dec_head.to(device)
    params = list(enc.parameters()) + list(dec_up.parameters()) + list(dec_head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    tr = DM.loader("train", a.batch_size, True, a.num_workers, "r8")
    va = DM.loader("val", 32, False, a.num_workers, "r8")
    steps = a.epochs * len(tr); warm = max(1, int(a.warmup_ep * len(tr)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    wlat = cos_lat(256, device).view(1, 1, 256, 1)

    def decode(z):
        x = dec_up[0](z)                      # fine skip of the acoustic model = zeros here
        for st in dec_up[1:]:
            x = st(x)
        return torch.sigmoid(dec_head(x))

    def run_val():
        # same latent masking as training, from a FIXED generator, so the selection metric measures
        # completion from partial structure (the prior), not the identity map; mask_frac 0 = plain AE
        enc.eval(); dec_up.eval(); dec_head.eval()
        se = n = 0.0
        gval = torch.Generator(device=device); gval.manual_seed(1234)
        with torch.no_grad():
            for b in va:
                gt = b["depth"].to(device); m = b["mask"].to(device)
                if a.scramble_patch > 0:
                    gt, m = _scramble(gt, m, a.scramble_patch, gval)
                m = m * wlat
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = enc(_mask_input(gt, a.input_mask_frac, gval))
                    if a.mask_frac > 0:
                        keep = (torch.rand(z.shape[0], 1, z.shape[2], z.shape[3], device=device,
                                           generator=gval) >= a.mask_frac)
                        z = z * keep
                    D = decode(z)
                se += float(((D.float() - gt).abs() * m).sum()) * a.max_depth
                n += float(m.sum())
        return se / max(n, 1e-6)

    best = 1e9; hist = []
    json.dump({"args": vars(a), "split_sizes": {"train": len(tr.dataset), "val": len(va.dataset)}},
              open(os.path.join(rd, "manifest.json"), "w"), indent=2)
    for ep in range(a.epochs):
        enc.train(); dec_up.train(); dec_head.train()
        t0 = time.time(); run = 0.0; nb = 0
        for b in tr:
            gt = b["depth"].to(device, non_blocking=True)
            m = b["mask"].to(device)
            if a.scramble_patch > 0:
                gt, m = _scramble(gt, m, a.scramble_patch)
            m = m * wlat
            z = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = enc(_mask_input(gt, a.input_mask_frac))
                if a.mask_frac > 0:
                    keep = (torch.rand(z.shape[0], 1, z.shape[2], z.shape[3], device=device) >= a.mask_frac)
                    z = z * keep
                D = decode(z)
            loss = ((D.float() - gt).abs() * m).sum() / m.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            run += float(loss.detach()); nb += 1
        v = run_val(); hist.append({"ep": ep, "loss": run / max(nb, 1), "val_mae_m": v})
        print(f"[ep {ep:02d}] {time.time()-t0:.1f}s loss={run/max(nb,1):.4f} ae_val_MAE={v:.4f}m", flush=True)
        if v < best:
            best = v
            dec_state = {f"up_stages.{k}": t for k, t in dec_up.state_dict().items()}
            dec_state.update({f"head.{k}": t for k, t in dec_head.state_dict().items()})
            torch.save({"dec_state": dec_state, "ae_val_mae_m": best, "epoch": ep,
                        "enc_state": enc.state_dict(), "args": vars(a)},
                       os.path.join(rd, "geo_dec.pth"))
    json.dump({"best_ae_val_mae_m": best, "hist": hist}, open(os.path.join(rd, "train_done.json"), "w"), indent=2)
    print(f"done best_ae_val={best:.4f}m -> {rd}/geo_dec.pth", flush=True)


if __name__ == "__main__":
    main()
