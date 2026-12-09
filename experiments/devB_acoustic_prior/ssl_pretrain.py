#!/usr/bin/env python3
"""Developer-B stage 1: self-supervised pretraining of the OAA encoder on unpaired echoes (DESIGN.md §2, M1).

  python experiments/devB_acoustic_prior/ssl_pretrain.py --run-name ssl_b1_s0 --out-dir <dir> \
      --sources replica,mp3d --epochs 6 --batch-size 4 --accum 4 --lr 3e-4 --seed 0 [--deterministic]
  arms: B1 default (T1+T2+T3, pose queries); B0 --w-t1 0 --w-t3 0 --no-pose-query (plain multichannel MAE);
        control 2 --pose-shuffle; control 3 --time-scramble; pool-size control --sources replica

Writes <out-dir>/<run-name>/{last.pth, ssl_done.json, log.txt}. last.pth = {"state_dict": full OAAv2Depth state_dict
(encoder path trained, decoder at its seeded init), "encoder_keys": [...], "args": reference-recipe model args so
core.ckpt.build() rebuilds it, "ssl": {args, pool stats, final losses}}. Stage 2 uses train_oaa.py --init <last.pth>
--init-encoder-only (loads only encoder_keys).
"""
import os, sys, json, time, math, argparse
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
os.environ.setdefault("AUG_CAPTURE", "0"); os.environ.pop("REPLICA_SPEC_CACHE", None); os.environ.pop("MP3D_SPEC_CACHE", None)
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from model.oaa import OAAv2Depth
from experiments.devB_acoustic_prior.ssl_data import EchoPool, pool_stats
from experiments.devB_acoustic_prior.ssl_model import (SSLModel, token_grid_target, grid_to_tokens, make_masks,
                                                        apply_input_masks, encoder_state_dict)

p = argparse.ArgumentParser()
p.add_argument("--run-name", required=True); p.add_argument("--out-dir", required=True)
p.add_argument("--sources", default="replica,mp3d"); p.add_argument("--epochs", type=int, default=6)
p.add_argument("--run-epochs", type=int, default=0, help="stop after this many epochs but keep the --epochs LR schedule (controls matched to the 1-epoch B1 checkpoint)")
p.add_argument("--batch-size", type=int, default=4); p.add_argument("--accum", type=int, default=4)
p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--warmup-ep", type=float, default=0.5); p.add_argument("--seed", type=int, default=0)
p.add_argument("--num-workers", type=int, default=6); p.add_argument("--gain-db", type=float, default=3.0)
p.add_argument("--k-hidden", default="1,2", help="hidden headings per sample, drawn per batch from this set")
p.add_argument("--t2-ratio", type=float, default=0.5)
p.add_argument("--w-t1", type=float, default=1.0); p.add_argument("--w-t2", type=float, default=1.0); p.add_argument("--w-t3", type=float, default=1.0)
p.add_argument("--no-pose-query", action="store_true"); p.add_argument("--pose-shuffle", action="store_true")
p.add_argument("--time-scramble", action="store_true")
p.add_argument("--deterministic", action="store_true"); p.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many optimizer steps")
p.add_argument("--stats-n", type=int, default=256); p.add_argument("--amp", default="bf16", choices=["bf16", "off"])
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
if a.deterministic:
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = os.path.join(a.out_dir, a.run_name); os.makedirs(out, exist_ok=True)
logf = open(os.path.join(out, "log.txt"), "a")
def log(*s):
    msg = " ".join(str(x) for x in s); print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

# ---- data --------------------------------------------------------------------------------------------
sources = tuple(a.sources.split(","))
ds = EchoPool(sources, "train", "r8", gain_db=a.gain_db)
log(f"[pool] {ds.counts()} items={len(ds)} view_pose={ds.view_pose}")
g = torch.Generator().manual_seed(a.seed)
ld = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers, drop_last=True, pin_memory=True,
                generator=g, persistent_workers=a.num_workers > 0)
st = pool_stats(ds, n=a.stats_n, seed=a.seed, workers=min(4, a.num_workers))
st = {k: v.to(dev) for k, v in st.items()}
log("[stats] " + ", ".join(f"{k}={v.mean().item():.3f}" for k, v in st.items() if k.endswith("_mean")))

# ---- model: the reference recipe's OAAv2Depth (args as in configs/replica/oaa_r8_fin.json) ----------------
model_args = dict(model="oaa", nviews=8, data_mode="r8", dim=256, rounds=2, lift_h=16, lift_w=32, dec_deep=True,
                  max_depth=10.0, cond_mode="adaln", full_res_enc=True, multi_scale_lift=True, rounds_wired=True)
base = OAAv2Depth(C=256, nviews=8, in_ch=1, rounds=2, lh=16, lw=32, dec_deep=True, max_depth=10.0)
base.view_pose = list(ds.view_pose)
model = SSLModel(base, pose_query=not a.no_pose_query).to(dev)
n_enc = sum(v.numel() for v in encoder_state_dict(base).values()); n_heads = sum(v.numel() for v in model.heads.parameters())
log(f"[model] encoder-path params {n_enc/1e6:.2f}M, SSL heads {n_heads/1e6:.2f}M")
_ENC = ("enc", "enc_extra", "tf_pe", "pose_emb", "intra", "inter")
params = [v for k, v in model.named_parameters() if k.startswith("base.") and k[5:].split(".")[0] in _ENC]
params += list(model.heads.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
steps_per_ep = len(ld) // a.accum; total = a.epochs * steps_per_ep; warm = max(1, int(a.warmup_ep * steps_per_ep))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total - warm)))))
log(f"[sched] steps/ep {steps_per_ep} total {total} warm {warm}; trainable tensors {len(params)}")
log(f"[baseline] T1 copy/pool-mean baseline in standardised units = {0.072 / float(st['tok_std']):.3f} (M0: 0.072 log1p-L1 / tok_std); T1 must go well below it")
k_set = [int(x) for x in a.k_hidden.split(",")]
amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=(a.amp == "bf16" and dev.type == "cuda"))
gen = torch.Generator().manual_seed(a.seed + 1)
lh, lw, N, nheads = 16, 32, 8, 4

def z(x, name):
    return (x - st[name + "_mean"]) / st[name + "_std"]

step = 0; t0 = time.time(); hist = []
for ep in range(a.epochs):
    model.train(); run = {"t1": 0.0, "t2": 0.0, "t3": 0.0, "n": 0}
    for it, b in enumerate(ld):
        spec = b["spec"].to(dev, non_blocking=True)                                        # (B, 8, 256, 512)
        B = spec.shape[0]
        if a.time_scramble:                                                                # control 3: destroy arrival-time order
            perm = torch.randperm(spec.shape[-1], generator=gen).to(dev); spec = spec[..., perm]
        vp = list(ds.view_pose)
        if a.pose_shuffle:                                                                 # control 2: pose no longer tells which heading
            perm = torch.randperm(N, generator=gen).tolist(); vp = [vp[i] for i in perm]
        k = k_set[int(torch.randint(len(k_set), (1,), generator=gen))]
        hidden_idx, obs_valid, t2_mask = make_masks(B, N, nheads, k, a.t2_ratio, lh, lw, gen, dev)
        x_in = apply_input_masks(spec, obs_valid, t2_mask, lh, lw)
        with torch.autocast(**amp):
            out_ = model(x_in, vp, obs_valid, hidden_idx)
        tgt_grid = token_grid_target(spec)                                                 # (B, N, 64, 128)
        tg = (tgt_grid - st["tok_mean"]) / st["tok_std"]
        # T1: hidden observations' grids
        t1_tgt = torch.gather(tg, 1, hidden_idx[:, :, None, None].expand(-1, -1, tg.shape[2], tg.shape[3]))
        l_t1 = (out_["t1"].float() - t1_tgt).abs().mean()
        # T2: masked tokens of visible observations
        tok_tgt = grid_to_tokens(tg, lh, lw)                                               # (B, N, M, 16)
        m2 = t2_mask.unsqueeze(-1).to(tok_tgt.dtype)
        l_t2 = ((out_["t2"].float() - tok_tgt).abs() * m2).sum() / (m2.sum() * tok_tgt.shape[-1]).clamp_min(1.0)   # mean over masked tokens x 16 values
        # T3: arrival structure of the hidden observations
        onset = z(b["onset"].to(dev), "onset"); prof = z(b["profile"].to(dev), "profile"); ild = z(b["ild"].to(dev), "ild")
        o_t = torch.gather(onset, 1, hidden_idx); p_t = torch.gather(prof, 1, hidden_idx[:, :, None].expand(-1, -1, prof.shape[-1]))
        l_t3 = (out_["onset"].float() - o_t).abs().mean() + (out_["profile"].float() - p_t).abs().mean()
        if out_["ild"] is not None:
            hid_heads = hidden_idx[:, 0::2] // 2                                            # (B, k) heading ids
            i_t = torch.gather(ild, 1, hid_heads[:, :, None].expand(-1, -1, ild.shape[-1]))
            l_t3 = l_t3 + (out_["ild"].float() - i_t).abs().mean()
        loss = a.w_t1 * l_t1 + a.w_t2 * l_t2 + a.w_t3 * l_t3
        if not torch.isfinite(loss):
            log(f"[warn] non-finite loss at ep {ep} it {it}; batch skipped"); opt.zero_grad(set_to_none=True); continue
        (loss / a.accum).backward()
        run["t1"] += float(l_t1.detach()); run["t2"] += float(l_t2.detach()); run["t3"] += float(l_t3.detach()); run["n"] += 1
        if (it + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 50 == 0:
                n = max(1, run["n"]); log(f"[ep {ep} step {step}/{total}] t1 {run['t1']/n:.4f} t2 {run['t2']/n:.4f} t3 {run['t3']/n:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s")
            if a.max_steps and step >= a.max_steps:
                break
    n = max(1, run["n"]); rec = {"epoch": ep, "t1": run["t1"] / n, "t2": run["t2"] / n, "t3": run["t3"] / n, "steps": step, "sec": time.time() - t0}
    hist.append(rec); log(f"[ep {ep} done] {json.dumps(rec)}")
    ck = {"state_dict": base.state_dict(), "encoder_keys": sorted(encoder_state_dict(base).keys()), "args": model_args,
          "ssl": {"args": vars(a), "stats": {k: v.cpu() for k, v in st.items()}, "hist": hist, "heads_state": model.heads.state_dict(),
                  "sources": ds.counts(), "view_pose": ds.view_pose}}
    torch.save(ck, os.path.join(out, "last.pth"))
    if ep == 0 or (ep + 1) % 2 == 0:
        torch.save(ck, os.path.join(out, f"ep{ep:02d}.pth"))          # epoch-1 checkpoint = the pre-registered first stop (DESIGN §7c)
    if a.max_steps and step >= a.max_steps:
        break
    if a.run_epochs and ep + 1 >= a.run_epochs:
        log(f"[stop] --run-epochs {a.run_epochs} reached (schedule kept for {a.epochs})"); break
json.dump({"args": vars(a), "hist": hist, "sources": ds.counts(), "n_items": len(ds), "steps": step, "sec": time.time() - t0},
          open(os.path.join(out, "ssl_done.json"), "w"), indent=1)
log(f"[done] {step} steps in {time.time()-t0:.0f}s -> {out}/last.pth")
