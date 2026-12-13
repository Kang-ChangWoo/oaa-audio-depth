"""Regress the 24 sector means directly from audio, then feed them to the SAVED learned layout prior.

Registered in PREREG_layout_regression_20261213.md (read that first). The audio depth model's trunk
(initialised from the run's best.pth) is fine-tuned with a small head that outputs the 24 means; the dense
decoder is not used. Fixed schedule, last weights, no selection on val. Gates as in the other layout-prior
scorers: a failed gate writes <name>_INVALID.json and exits 3.

  DATA_MODULE=data_0422 CUDA_VISIBLE_DEVICES=<n> python experiments/geoprior_20261208/layout_regress.py \
      --seed 0 --prior-dir <dir with layout_prior_learned_s{0,1}.pth> comparison_geoprior/geoF_ctrlw4_det_s0
"""
import argparse, json, math, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE)); os.chdir(REPO)
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from core.data import get_data_module
from core.metrics import cos_lat
from _inp import prepare, load as load_run
from layout_prior_audio_check import predict, native_mae, boot, audio_gate, mean_gate, finish
from layout_prior_learned import Prior, sector_means, SECTORS

EPOCHS, BATCH, ACCUM, LR_HEAD, LR_TRUNK, WD, WARMUP_STEPS = 6, 3, 11, 5e-4, 5e-5, 1e-4, 60
PRIOR_SEEDS = (0, 1)


class LayoutHead(nn.Module):
    """Ray tokens on the 16x32 ERP lattice -> 8 whole-sector means and 2x8 upper / lower means, in [0,1]."""
    def __init__(self, C):
        super().__init__()
        self.half_mlp = nn.Sequential(nn.Linear(C, 256), nn.GELU(), nn.Linear(256, 1))
        self.full_mlp = nn.Sequential(nn.Linear(C, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(self, tok, lh, lw):
        x = tok.float().transpose(1, 2).reshape(len(tok), -1, lh, lw)
        half = self.half_mlp(F.adaptive_avg_pool2d(x, (2, SECTORS)).permute(0, 2, 3, 1))[..., 0]     # (B,2,8)
        full = self.full_mlp(F.adaptive_avg_pool2d(x, (1, SECTORS)).permute(0, 2, 3, 1))[..., 0, :, 0]  # (B,8)
        return torch.sigmoid(torch.cat((full, half.flatten(1)), 1))


def base_map(desc, H=256, W=512):
    """Piecewise-constant map defined by the 16 upper / lower means (as sector_means builds it)."""
    halves = desc[:, SECTORS:].view(len(desc), 2, SECTORS)
    return halves.repeat_interleave(H // 2, 1).repeat_interleave(W // SECTORS, 2)[:, None]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--prior-dir", required=True)
    ap.add_argument("--smoke", type=int, default=0, help="code test: this many micro-batches, no metric printed or kept")
    a = ap.parse_args()
    if os.environ.get("DATA_MODULE") != "data_0422" or os.environ.get("R0422_SPLIT", "off3") != "off3":
        raise SystemExit("Source env.local.sh and set DATA_MODULE=data_0422 for the off3 split.")
    if not a.run.rstrip("/").endswith(f"_s{a.seed}"):
        raise SystemExit("The regressor seed must match the audio run's seed (registered pairing).")
    dev = "cuda"
    DM = get_data_module()
    val = DM._Base("val", "r8")
    scenes = np.array([s for s, _ in val.samples])
    md = float(DM.MAX_DEPTH)
    lat = cos_lat(256, dev).view(1, 1, -1, 1)

    # ---- the unchanged audio depth model: A, and the layout read off its prediction
    pred, depth, mask, ids, run_md = predict(a.run, DM, dev)
    if ids != list(range(len(val))) or run_md != md or len(val) != 1200:
        raise ValueError("Unexpected val order, size or max depth")
    A = native_mae(pred, depth, mask, md)
    gates = [audio_gate(a.run, A)]

    @torch.no_grad()
    def desc_of(d, w):
        return torch.cat([sector_means(d[i:i + 64].to(dev), w[i:i + 64].to(dev) * lat)[0].cpu()
                          for i in range(0, len(d), 64)])
    gt_desc = desc_of(depth, mask)
    dense_desc = desc_of(pred, torch.ones_like(mask))          # inference-legal: no GT mask
    dense_desc_gtmask = desc_of(pred, mask)                    # stricter reference: borrows the GT validity mask
    del pred

    # ---- regressor: trunk from the same checkpoint, decoder bypassed, fresh head
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    import random; random.seed(a.seed)
    model, dmode, nch, kind, poses, ck = load_run(a.run, DM, "best", dev)
    inp = prepare(DM, ck["args"])
    model._decode = lambda h, fine, poses_, obs_valid=None: h          # forward now returns the ray tokens (B,M,C)
    for name, p in model.named_parameters():                           # decoder-side weights are unused
        if name.startswith(("up_stages", "head", "fine_to_dec")):
            p.requires_grad_(False)
    head = LayoutHead(model.C).to(dev)
    trunk = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": head.parameters(), "lr": LR_HEAD}, {"params": trunk, "lr": LR_TRUNK}],
                            weight_decay=WD)
    gen = torch.Generator().manual_seed(a.seed)
    tr = DM.loader("train", BATCH, True, 6, dmode, generator=gen)
    steps = EPOCHS * math.ceil(len(tr) / ACCUM)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP_STEPS) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / steps))))

    def run_model(b):
        x = inp(b, nch, dmode, dev)
        with torch.autocast(dev, dtype=torch.bfloat16):
            tok = model(x, view_poses=poses) if poses is not None else model(x)
        return head(tok, model.lh, model.lw)

    log, t0, skipped = [], time.time(), 0
    model.train(); head.train(); opt.zero_grad()
    for ep in range(EPOCHS):
        tot, n = 0.0, 0
        for i, b in enumerate(tr):
            d, m = b["depth"].to(dev), b["mask"].to(dev)
            target = sector_means(d, m * lat)[0]
            loss = (run_model(b) - target).abs().mean()
            if torch.isfinite(loss):
                (loss / ACCUM).backward(); tot += float(loss.detach()); n += 1
            else:
                skipped += 1
            if (i + 1) % ACCUM == 0 or (i + 1) == len(tr):
                gnorm = torch.nn.utils.clip_grad_norm_(trunk + list(head.parameters()), 1.0)
                if bool(torch.isfinite(gnorm)):
                    opt.step()
                sched.step(); opt.zero_grad()
            if a.smoke and i + 1 >= a.smoke:
                break
        log.append(tot / max(n, 1) * md)
        print(f"epoch {ep + 1}/{EPOCHS} train_layout_mae_m {log[-1]:.4f} elapsed_min {(time.time() - t0) / 60:.1f}",
              file=sys.stderr, flush=True)
        if a.smoke:
            break
    train_min = (time.time() - t0) / 60
    if not a.smoke:
        torch.save({"head": head.state_dict(), "model": model.state_dict(), "seed": a.seed, "train_layout_mae_m": log},
                   Path(a.prior_dir) / f"layout_regress_s{a.seed}.pth")

    # ---- val: regressed layout, then the saved priors
    model.eval(); head.eval()
    reg, vids = [], []
    with torch.no_grad():
        for b in DM.loader("val", 8, False, 5, dmode):
            reg.append(run_model(b).float().cpu()); vids += [int(i) for i in b["idx"]]
    reg_desc = torch.cat(reg)
    if vids != ids:
        raise ValueError("Unexpected val order in the regressor pass")
    del model

    def by_scene(x):
        return {s: float(x[scenes == s].mean()) for s in sorted(set(scenes))}

    def layout_err(desc):                                     # per image: mean |error| over the 24 means, metres
        return ((desc - gt_desc).abs().mean(1) * md).double().numpy()
    e_reg, e_dense, e_dense_m = layout_err(reg_desc), layout_err(dense_desc), layout_err(dense_desc_gtmask)
    rng = np.random.default_rng(0)
    out = {"prereg": "experiments/geoprior_20261208/PREREG_layout_regression_20261213.md",
           "audio_run": a.run, "seed": a.seed, "init": "trunk from the audio run's best.pth; fresh head; decoder bypassed",
           "epochs": EPOCHS, "batch": BATCH, "accum": ACCUM, "lr_head": LR_HEAD, "lr_trunk": LR_TRUNK,
           "weights": "last (no selection on val)", "train_layout_mae_m_per_epoch": log, "train_minutes": train_min,
           "skipped_nonfinite_microbatches": skipped,
           "dataset": "data_0422/off3/r8, original files", "split": "val", "n_val": len(val),
           "bootstrap": {"unit": "image", "n": 10000, "seed": 0},
           "audio": {"mae_m": float(A.mean()), "by_scene": by_scene(A)},
           "layout_error_m": {
               "what": "per image, mean absolute error of the 24 sector means against GT (GT mask), metres",
               "regressed": {"mean": float(e_reg.mean()), "by_scene": by_scene(e_reg), "per_image": e_reg.tolist()},
               "from_dense_prediction": {"mean": float(e_dense.mean()), "by_scene": by_scene(e_dense)},
               "from_dense_prediction_gt_mask": {"mean": float(e_dense_m.mean()), "by_scene": by_scene(e_dense_m)},
               "dense_minus_regressed": {**boot(e_dense - e_reg, rng), "by_scene": by_scene(e_dense - e_reg)},
               "dense_gt_mask_minus_regressed": {**boot(e_dense_m - e_reg, rng), "by_scene": by_scene(e_dense_m - e_reg)}},
           "priors": {}}
    for ps in PRIOR_SEEDS:
        prior = Prior().to(dev)
        prior.load_state_dict(torch.load(Path(a.prior_dir) / f"layout_prior_learned_s{ps}.pth", map_location="cpu")["state_dict"])
        prior.eval()

        @torch.no_grad()
        def apply(desc):
            return torch.cat([prior(desc[i:i + 64].to(dev), base_map(desc[i:i + 64].to(dev))).cpu()
                              for i in range(0, len(desc), 64)])
        O = native_mae(apply(gt_desc), depth, mask, md)
        stored = json.load(open(HERE / "results" / f"layout_prior_learned_val_s{ps}.json"))["oracle_prior"]["mae_m"]
        gates.append(mean_gate(f"saved learned prior seed {ps} reproduces its stored oracle-fed val score", O.mean(), stored))
        R = native_mae(apply(reg_desc), depth, mask, md)
        Dn = native_mae(apply(dense_desc), depth, mask, md)
        out["priors"][f"prior_s{ps}"] = {
            "oracle_fed": {"mae_m": float(O.mean()), "by_scene": by_scene(O)},
            "fed_from_dense_prediction": {"mae_m": float(Dn.mean()), "by_scene": by_scene(Dn)},
            "fed_regressed": {"mae_m": float(R.mean()), "by_scene": by_scene(R), "per_image_mae_m": R.tolist()},
            "audio_minus_fed_regressed": {**boot(A - R, rng), "by_scene": by_scene(A - R)}}
    if a.smoke:
        ok = all(g["passed"] for g in gates)
        print(json.dumps({"smoke": True, "gates": gates, "reg_desc_shape": list(reg_desc.shape),
                          "train_minutes_for_microbatches": [a.smoke, train_min]}, indent=1))
        raise SystemExit(0 if ok else 3)
    out = finish(out, gates, HERE / "results" / f"layout_regress_val_s{a.seed}.json")
    out["layout_error_m"]["regressed"].pop("per_image")
    for p in out["priors"].values():
        p["fed_regressed"].pop("per_image_mae_m")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
