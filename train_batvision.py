"""BatVision baseline trainer (CNN recipe — note the LR differs from OAA's on purpose).

Recipe: masked L1, AdamW lr 2e-3 wd 1e-4, warmup 1 epoch + cosine, batch 32, 30 epochs, no EMA.
Run:  python train_batvision.py --run-name bat_r8_s0 --mode r8
With AUG_CAPTURE=1 AUG_PAIRED=1, add --paired-clean for clean-view GT loss and/or
--consist-w W for masked L1 against the detached clean prediction (both off by default).
"""
import os, json, math, time, argparse
import numpy as np
import torch

# --stft-override NFFT/WIN/HOP (2026-10-30): the data module reads STFT_NFFT/STFT_WIN/STFT_HOP at
# IMPORT time, so the value must land in os.environ before `get_data_module()` below. Mirrors
# train_oaa.py's flag. With the flag absent this block is a no-op: nothing is written to the
# environment and no import order changes, so the reference path is untouched.
import sys as _sys
_sa = [v for i, v in enumerate(_sys.argv) if i and _sys.argv[i - 1] == "--stft-override"]
if _sa:
    _n, _w, _h = (int(x) for x in _sa[0].split("/"))
    os.environ["STFT_NFFT"], os.environ["STFT_WIN"], os.environ["STFT_HOP"] = str(_n), str(_w), str(_h)
from core.data import get_data_module
from core.metrics import cos_lat
_DM = get_data_module()          # DATA_MODULE=data_mp3d (default) | data_0422
loader, IN_CH = _DM.loader, _DM.IN_CH
from model.batvision import RotDepth


@torch.no_grad()
def quick_val(model, va, device, max_depth, wlat, nch):
    """cos-latitude-weighted val MAE (metres) of a spectrogram model."""
    model.eval(); tot = wn = 0.0
    for b in va:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            D = model(b["spec"][:, :nch].to(device)).float() * max_depth
        gt = b["depth"].to(device) * max_depth
        w = wlat * b["mask"].to(device)
        tot += ((D - gt).abs() * w).sum().item(); wn += w.sum().item()
    return tot / max(wn, 1e-6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--stft-override", default=None, metavar="NFFT/WIN/HOP",
                   help="e.g. 512/400/160 (released recipe); overrides the STFT_* env (see top of file)")
    p.add_argument("--mode", default="r2")   # data.py: r2/cB/r6/r8 ; data_0422: r2/fb
    p.add_argument("--paired-clean", action="store_true", help="also supervise the paired clean view")
    p.add_argument("--consist-w", type=float, default=0.0, help="weight for masked L1 consistency with the clean view")
    p.add_argument("--ngf", type=int, default=64)
    p.add_argument("--feat-c", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup-ep", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-depth", type=float, default=10.0)
    p.add_argument("--out-dir", default="out")
    p.add_argument("--init", default="")   # best.pth: load weights only, fresh optimizer/schedule (fine-tune)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda")
    rd = os.path.join(a.out_dir, a.run_name); os.makedirs(rd, exist_ok=True)

    tr = loader("train", a.batch_size, True, a.num_workers, a.mode)
    va = loader("val", 32, False, a.num_workers, a.mode)
    model = RotDepth(in_ch=IN_CH[a.mode], feat_c=a.feat_c, ngf=a.ngf).to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        print(f"[init] weights from {a.init}", flush=True)
    print(f"[cfg] {vars(a)} in_ch={IN_CH[a.mode]} params={sum(x.numel() for x in model.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * len(tr); warm = max(1, int(a.warmup_ep * len(tr)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    wlat = cos_lat(256, device).view(1, 1, 256, 1)

    best = 1e9; hist = []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        for b in tr:
            spec = b["spec"].to(device, non_blocking=True)
            gt = b["depth"].to(device); mask = b["mask"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                D = model(spec)
            loss = ((D.float() - gt).abs() * mask).sum() / mask.sum().clamp(min=1e-6)
            if (a.paired_clean or a.consist_w > 0) and "spec_clean" in b:
                spec_c = b["spec_clean"].to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    Dc = model(spec_c)
                if torch.isfinite(Dc).all():
                    if a.paired_clean:
                        clean_loss = ((Dc.float() - gt).abs() * mask).sum() / mask.sum().clamp(min=1e-6)
                        loss = loss + clean_loss
                    if a.consist_w > 0:
                        delta = (D.float() - Dc.detach().float()).abs()
                        m = mask.float()
                        loss = loss + a.consist_w * (delta * m).sum() / m.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run += float(loss.detach()); nb += 1
        run /= max(nb, 1)
        vmae = quick_val(model, va, device, a.max_depth, wlat, IN_CH[a.mode])
        hist.append({"epoch": ep, "loss": run, "val_mae_m": vmae})
        print(f"[ep {ep:02d}] {time.time()-t0:5.1f}s loss={run:.4f} val_MAE={vmae:.4f}m", flush=True)
        if vmae < best:
            best = vmae
            torch.save({"state_dict": model.state_dict(), "args": vars(a)}, os.path.join(rd, "best.pth"))
    torch.save({"state_dict": model.state_dict(), "args": vars(a)}, os.path.join(rd, "last.pth"))
    json.dump({"best_val_mae_m": best, "hist": hist, "args": vars(a)},
              open(os.path.join(rd, "train_done.json"), "w"), indent=2)
    print(f"[done] best val MAE={best:.4f}m -> {rd}", flush=True)


if __name__ == "__main__":
    main()
