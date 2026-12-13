"""Learned depth-only layout prior: 24 sector means -> 256x512 depth map, trained on train GT depth only.

Registered in PREREG_learned_layout_prior_20261213.md (read that first). Fixed schedule, last weights,
no selection on val. Scored on Replica off3 val with the table metric, with the 24 means taken from
(O) the held-out GT depth and (P) each audio run's own prediction, against (A) the audio run itself.

  DATA_MODULE=data_0422 CUDA_VISIBLE_DEVICES=<n> python experiments/geoprior_20261208/layout_prior_learned.py \
      --seed 0 --ckpt-dir <dir outside the repo> RUN_DIR [RUN_DIR ...]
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
from layout_prior_audio_check import predict, native_mae, boot, audio_gate, finish

SECTORS, EPOCHS, BATCH, LR, WD = 8, 200, 32, 3e-4, 1e-4


def sector_means(depth, weight):
    """(B,1,H,W) -> 24 means [8 whole, 8 upper, 8 lower] and the piecewise-constant map they define.
    Empty cells fall back to the sector mean, empty sectors to the image mean (as layout_prior_check)."""
    B, _, H, W = depth.shape
    shape = (B, 2, H // 2, SECTORS, W // SECTORS)
    num = (depth * weight).view(shape).sum((2, 4)); den = weight.view(shape).sum((2, 4))      # (B,2,8)
    image = num.sum((1, 2)) / den.sum((1, 2)).clamp_min(1e-9)
    full_den = den.sum(1)
    full = torch.where(full_den > 0, num.sum(1) / full_den.clamp_min(1e-9), image[:, None])
    halves = torch.where(den > 0, num / den.clamp_min(1e-9), full[:, None])
    base = halves.repeat_interleave(H // 2, 1).repeat_interleave(W // SECTORS, 2)[:, None]
    return torch.cat((full, halves.flatten(1)), 1), base


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(cin, cout, 3), nn.Conv2d(cout, cout, 3)
        self.n1, self.n2 = nn.GroupNorm(8, cout), nn.GroupNorm(8, cout)

    @staticmethod
    def pad(x):                                   # azimuth wraps, elevation replicates
        return F.pad(F.pad(x, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1), mode="replicate")

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = F.gelu(self.n1(self.c1(self.pad(x))))
        return F.gelu(self.n2(self.c2(self.pad(x))))


class Prior(nn.Module):
    """Residual on the piecewise-constant map defined by the 24 means."""
    def __init__(self):
        super().__init__()
        chans = [256, 192, 128, 96, 64, 48, 32]
        self.stem = nn.Sequential(nn.Linear(3 * SECTORS, 512), nn.GELU(), nn.Linear(512, chans[0] * 4 * 8))
        self.blocks = nn.Sequential(*[Block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.head = nn.Conv2d(chans[-1], 1, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, desc, base):
        x = self.stem(desc).view(len(desc), -1, 4, 8)
        return (base + self.head(self.blocks(x))).clamp(0, 1)


def load_split(ds):
    depth = torch.empty((len(ds), 1, 256, 512), dtype=torch.float16)
    mask = torch.empty((len(ds), 1, 256, 512), dtype=torch.bool)
    for i, s in enumerate(ds.samples):
        d, m = ds._depth(*s)
        depth[i], mask[i] = d, m > 0
    return depth, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ckpt-dir", required=True)
    a = ap.parse_args()
    if os.environ.get("DATA_MODULE") != "data_0422" or os.environ.get("R0422_SPLIT", "off3") != "off3":
        raise SystemExit("Source env.local.sh and set DATA_MODULE=data_0422 for the off3 split.")
    dev = "cuda"
    DM = get_data_module()
    train, val = DM._Base("train", "r8"), DM._Base("val", "r8")
    scenes = np.array([s for s, _ in val.samples])
    if len(train) != 4800 or len(val) != 1200 or {s for s, _ in train.samples} & set(scenes):
        raise ValueError("Expected the complete scene-disjoint Replica off3 train and val splits")
    md = float(DM.MAX_DEPTH)
    lat = cos_lat(256, dev).view(1, 1, -1, 1)

    tr_depth, tr_mask = load_split(train)
    print(f"Loaded {len(train)} train maps", file=sys.stderr, flush=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model = Prior().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * (len(train) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05)
    gen = torch.Generator().manual_seed(a.seed)
    log, t0 = [], time.time()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(train), generator=gen)
        tot = 0.0
        for k in range(len(train) // BATCH):
            idx = perm[k * BATCH:(k + 1) * BATCH]
            d, m = tr_depth[idx].to(dev).float(), tr_mask[idx].to(dev).float()
            # Augment: mirror and yaw roll (the kNN prior also yaw-shifts these maps); means follow the augmented map.
            if torch.rand((), generator=gen) < 0.5:
                d, m = d.flip(-1), m.flip(-1)
            roll = int(torch.randint(0, 512, (), generator=gen))
            d, m = d.roll(roll, -1), m.roll(roll, -1)
            w = m * lat
            desc, base = sector_means(d, w)
            loss = (((model(desc, base) - d).abs() * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-6)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += float(loss)
        log.append(tot / (len(train) // BATCH) * md)
        if (ep + 1) % 10 == 0:
            print(f"epoch {ep + 1}/{EPOCHS} train_mae_m {log[-1]:.4f} elapsed_min {(time.time() - t0) / 60:.1f}",
                  file=sys.stderr, flush=True)
    del tr_depth, tr_mask
    Path(a.ckpt_dir).mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "seed": a.seed, "train_mae_m": log},
               Path(a.ckpt_dir) / f"layout_prior_learned_s{a.seed}.pth")
    model.eval()

    @torch.no_grad()
    def apply(depth, weight):
        out = []
        for i in range(0, len(depth), 64):
            d, w = depth[i:i + 64].to(dev), weight[i:i + 64].to(dev) * lat
            out.append(model(*sector_means(d, w)).cpu())
        return torch.cat(out)

    def by_scene(x):
        return {s: float(x[scenes == s].mean()) for s in sorted(set(scenes))}

    out = {"prereg": "experiments/geoprior_20261208/PREREG_learned_layout_prior_20261213.md",
           "seed": a.seed, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": WD,
           "params": sum(p.numel() for p in model.parameters()), "weights": "last (no selection)",
           "train_mae_m_first_last": [log[0], log[-1]], "train_minutes": (time.time() - t0) / 60,
           "dataset": "data_0422/off3/r8, original files", "split": "val", "n_val": len(val),
           "bootstrap": {"unit": "image", "n": 10000, "seed": 0}, "runs": {}}
    gt, gates = None, []          # gate (same statistic and tolerance as the kNN registration): each audio run
    for rd in a.runs:              # must reproduce the mean of its archived per-image val scores within 0.001 m
        pred, depth, mask, ids, run_md = predict(rd, DM, dev)
        if ids != list(range(len(val))) or run_md != md:
            raise ValueError("Unexpected val order or max depth")
        if gt is None:
            gt = (depth, mask)
            O = native_mae(apply(depth, mask), depth, mask, md)
            base_O = native_mae(sector_means(depth, mask * lat.cpu())[1], depth, mask, md)
            out["oracle_prior"] = {"mae_m": float(O.mean()), "by_scene": by_scene(O), "per_image_mae_m": O.tolist(),
                                   "piecewise_only_mae_m": float(base_O.mean())}
        elif not (torch.equal(gt[0], depth) and torch.equal(gt[1], mask)):
            raise ValueError("Runs disagree on val targets")
        A = native_mae(pred, depth, mask, md)
        gates.append(audio_gate(rd, A))
        P = native_mae(apply(pred, torch.ones_like(mask)), depth, mask, md)   # no GT depth or mask at inference
        PM = native_mae(apply(pred, mask), depth, mask, md)                  # diagnostic: GT validity mask, no GT depth
        rng = np.random.default_rng(0)
        out["runs"][rd] = {
            "audio_fed_prior_gt_mask_diagnostic": {"mae_m": float(PM.mean()), "by_scene": by_scene(PM),
                                                   **{"audio_minus": boot(A - PM, np.random.default_rng(0))}},
            "audio": {"mae_m": float(A.mean()), "by_scene": by_scene(A)},
            "audio_fed_prior": {"mae_m": float(P.mean()), "by_scene": by_scene(P), "per_image_mae_m": P.tolist()},
            "audio_minus_oracle_prior": {**boot(A - O, rng), "by_scene": by_scene(A - O)},
            "audio_minus_audio_fed_prior": {**boot(A - P, rng), "by_scene": by_scene(A - P)},
        }
    dst = HERE / "results" / f"layout_prior_learned_val_s{a.seed}.json"
    out = finish(out, gates, dst)
    for k in ("oracle_prior",):
        out[k].pop("per_image_mae_m")
    for r in out["runs"].values():
        r["audio_fed_prior"].pop("per_image_mae_m")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
