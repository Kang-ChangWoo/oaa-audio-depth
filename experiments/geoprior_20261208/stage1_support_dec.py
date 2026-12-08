"""Stage 1 for method D: geometry prior conditioned on direction-wise range support.

Learns, from DEPTH MAPS ONLY (no audio), the map  q (B,K,16,32) -> depth (B,1,256,512), where
q = range_support.depth_to_support(depth) made uncertain by corrupt_support(). The trained
modules are exactly OAAv2Depth's `ev_to_lat` + `up_stages` + `head` (taken from a model built
with range_evidence=K), so train_geo.py --range-evidence K --geo-dec-init loads all three and
stage 2 only has to learn  echo -> q.

Unlike the depth autoencoder (stage1_depth_ae.py) there is no learned encoder and no identity
solution: q discards the within-cell arrangement, so the decoder must supply it from a prior.

  DATA_MODULE=data_0422 python experiments/geoprior_20261208/stage1_support_dec.py \
      --run-name geo_sup_k32_s0 --K 32 --epochs 20 --batch-size 16 --out-dir comparison_geoprior
Writes <out>/<run>/geo_dec.pth = {"dec_state", "ae_val_mae_m" (corrupted support, fixed seed),
"clean_val_mae_m" (exact support = the ceiling of D), "args"} and train_done.json.
"""
import os, sys, json, math, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import torch
from core.data import get_data_module
from core.metrics import cos_lat
from model.oaa import OAAv2Depth
from range_support import depth_to_support, corrupt_support, angular_blur


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--K", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup-ep", type=float, default=2.0)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-depth", type=float, default=10.0)
    p.add_argument("--p-drop", type=float, default=0.5)
    p.add_argument("--max-blur", type=float, default=2.0)
    p.add_argument("--max-leak", type=float, default=0.5)
    p.add_argument("--max-ang", type=float, default=8.0,
                   help="max angular blur sigma in cells (8 = 90 deg); the array resolves direction coarsely")
    p.add_argument("--spacing", default="tof", choices=["tof", "log"])
    p.add_argument("--kind", default="hist", choices=["hist", "onset"],
                   help="hist = depth histogram per direction; onset = first-arrival (nearest) range per direction")
    p.add_argument("--out-dir", default="comparison_geoprior")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    DM = get_data_module(); device = torch.device("cuda")
    rd = os.path.join(a.out_dir, a.run_name); os.makedirs(rd, exist_ok=True)
    ref = OAAv2Depth(C=256, nviews=8, rounds=2, lh=16, lw=32, max_depth=a.max_depth, range_evidence=a.K)
    mods = {"ev_to_lat": ref.ev_to_lat.to(device), "up_stages": ref.up_stages.to(device), "head": ref.head.to(device)}
    del ref
    params = [q for m in mods.values() for q in m.parameters()]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    # depth-only items: stage 1 never touches audio, so skip the wav decode + STFT (the CPU cost
    # that dominates an epoch on slow nodes). Same index, order and depth loader as DM.RotSet.
    from torch.utils.data import DataLoader

    class _DepthOnly(DM._Base):
        def __getitem__(self, i):
            sc, front = self.samples[i]
            depth, mask = self._depth(sc, front)
            return {"depth": depth, "mask": mask, "idx": i}

    tr = DataLoader(_DepthOnly("train", "r8"), batch_size=a.batch_size, shuffle=True,
                    num_workers=a.num_workers, drop_last=True, pin_memory=True)
    va = DataLoader(_DepthOnly("val", "r8"), batch_size=32, shuffle=False, num_workers=a.num_workers)
    steps = a.epochs * len(tr); warm = max(1, int(a.warmup_ep * len(tr)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    wlat = cos_lat(256, device).view(1, 1, 256, 1)
    ckw = dict(p_drop=a.p_drop, max_blur=a.max_blur, max_leak=a.max_leak, max_ang=a.max_ang)

    def decode(q):
        x = mods["ev_to_lat"](q)
        for st in mods["up_stages"]:
            x = st(x)
        return torch.sigmoid(mods["head"](x))

    def run_val(corrupt, ang=None):
        """corrupt=True: the training corruption from a fixed generator (selection metric).
        ang=sigma (cells): exact support low-passed to that angular resolution; ang=1e6 leaves only
        the direction-averaged range profile. These give the identifiability ceiling curve."""
        for m in mods.values(): m.eval()
        se = n = 0.0
        g = torch.Generator(device=device); g.manual_seed(1234)
        with torch.no_grad():
            for b in va:
                gt = b["depth"].to(device); mk = b["mask"].to(device)
                q = depth_to_support(gt, mk, a.K, spacing=a.spacing, kind=a.kind)
                if corrupt:
                    q = corrupt_support(q, g, **ckw)
                if ang is not None:
                    sg = torch.full((q.shape[0],), float(ang), device=device)
                    q = angular_blur(q, sg, sg)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    D = decode(q)
                w = mk * wlat
                se += float(((D.float() - gt).abs() * w).sum()) * a.max_depth; n += float(w.sum())
        return se / max(n, 1e-6)

    best = 1e9; hist = []
    json.dump({"args": vars(a), "split_sizes": {"train": len(tr.dataset), "val": len(va.dataset)}},
              open(os.path.join(rd, "manifest.json"), "w"), indent=2)
    for ep in range(a.epochs):
        for m in mods.values(): m.train()
        t0 = time.time(); run = 0.0; nb = 0
        for b in tr:
            gt = b["depth"].to(device, non_blocking=True); mk = b["mask"].to(device)
            q = corrupt_support(depth_to_support(gt, mk, a.K, spacing=a.spacing, kind=a.kind), **ckw)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                D = decode(q)
            w = mk * wlat
            loss = ((D.float() - gt).abs() * w).sum() / w.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            run += float(loss.detach()); nb += 1
        vc, vclean = run_val(True), run_val(False)
        hist.append({"ep": ep, "loss": run / max(nb, 1), "val_mae_m": vc, "clean_val_mae_m": vclean})
        print(f"[ep {ep:02d}] {time.time()-t0:.1f}s loss={run/max(nb,1):.4f} val(corrupt)={vc:.4f}m "
              f"val(exact support)={vclean:.4f}m", flush=True)
        if vc < best:
            best = vc
            ds = {f"{k}.{n}": t for k, m in mods.items() for n, t in m.state_dict().items()}
            torch.save({"dec_state": ds, "ae_val_mae_m": best, "clean_val_mae_m": vclean, "epoch": ep,
                        "args": vars(a)}, os.path.join(rd, "geo_dec.pth"))
    sd = torch.load(os.path.join(rd, "geo_dec.pth"), map_location=device, weights_only=False)["dec_state"]
    for k, m in mods.items():
        m.load_state_dict({n[len(k) + 1:]: t for n, t in sd.items() if n.startswith(k + ".")})
    ceil = {"exact": run_val(False)}
    for sg in (1, 2, 4, 8, 1e6):                 # 11, 22, 45, 90 deg, direction-free range profile
        ceil[f"ang_sigma_{sg:g}_cells"] = run_val(False, sg)
    print("[ceiling] val MAE (m) by angular resolution of the support:", json.dumps(ceil), flush=True)
    json.dump({"best_ae_val_mae_m": best, "ceiling_val_mae_m": ceil, "hist": hist}, open(os.path.join(rd, "train_done.json"), "w"), indent=2)
    print(f"done best val(corrupt)={best:.4f}m -> {rd}/geo_dec.pth", flush=True)


if __name__ == "__main__":
    main()
