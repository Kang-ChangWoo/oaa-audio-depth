"""Angular-scale error decomposition + GT range-substitution oracle for ANY stored checkpoint (eval only).

Same quantities as experiments/geoprior_20261208/{err_scale_decomp,range_oracle}.py, computed in one pass, kept
per image, for every model family of the benchmark (OAA, BatVision, ResNet, ViT, EchoScan; EchoDiffusion in its
own environment) and for two controls (train-mean map; the model's prediction at the next position).

  python experiments/diagrows_20261215/diag_score.py --data replica|mp3d --split test|val --runs RUN [RUN ...]
         [--controls] [--limit N]
Writes results/<data>_<split>_<run>.json (summary, per scene) and $DIAG_OUT/<same>.npz (per image).
Gate (test, or where an archive exists): mean MAE within 0.002 m of the archived table value, else the file is
named *_INVALID.json and the script exits 3 at the end.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
DIRS = {"replica": "comparison", "mp3d": "comparison_mp3d"}
CKPT_ROOT = Path(os.environ["CKPT_ROOT"])            # checkout that holds comparison*/<run>/best.pth (read only)
GATE_M = 0.002
CELLS = [(16, 16), (64, 64), (128, 128), (256, 128), (256, 512)]
KEYS = ["mae", "w1_11deg", "w1_45deg", "w1_90deg", "w1_90deg_fullheight", "w1_image", "gt_image", "gt_90deg"]


def cells(x, ch, cw):
    B, _, H, W = x.shape
    return x.view(B, H // ch, ch, W // cw, cw).permute(0, 1, 3, 2, 4).reshape(B, -1, ch * cw)


def w1(P, G, m, w, ch, cw):
    p, g, ww, mm = (cells(t, ch, cw) for t in (P, G, w, m))
    big = 1e6; cwt = ww.sum(-1); nv = mm.sum(-1)
    ps = torch.where(mm > 0, p, torch.full_like(p, big)).sort(-1)[0]
    gs = torch.where(mm > 0, g, torch.full_like(g, big)).sort(-1)[0]
    k = torch.arange(p.shape[-1], device=P.device).view(1, 1, -1) < nv.unsqueeze(-1)
    return ((((ps - gs).abs() * k).sum(-1) / nv.clamp_min(1)) * cwt).sum(-1) / cwt.sum(-1).clamp_min(1e-8)


def remap(P, G, m):
    big = 1e6
    po = torch.where(m > 0, P, torch.full_like(P, big)).argsort(-1)
    gs = torch.where(m > 0, G, torch.full_like(G, big)).sort(-1)[0]
    return torch.zeros_like(P).scatter(-1, po, gs)


def measure(P, G, m, w):
    B, _, H, W = P.shape
    mae = lambda Q: ((Q - G).abs() * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-6)
    sec = lambda t: t.view(B, H, 4, W // 4).permute(0, 2, 1, 3).reshape(B * 4, -1)
    R = remap(sec(P), sec(G), sec(m)).view(B, 4, H, W // 4).permute(0, 2, 1, 3).reshape(B, 1, H, W)
    out = [mae(P)] + [w1(P, G, m, w, *c) for c in CELLS]
    out += [mae(remap(P.flatten(1), G.flatten(1), m.flatten(1)).view_as(P)), mae(R)]
    return torch.stack(out, 1).double().cpu().numpy()


def predictor(run_dir, DM, split, bs, dev, workers):
    """-> (iterator of (prediction in metres, batch), parameters)"""
    ck = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False); a = ck["args"]
    if run_dir.name.startswith("eco"):
        from model.echodiffusion import EchoDiffusionDepth
        mode = a.get("mode", "r2"); wm = a.get("wave_mode", "std"); md = a.get("max_depth", 10.0)
        wch = DM.IN_CH[mode] if wm == "all" else 2
        model = EchoDiffusionDepth(in_ch=DM.IN_CH[mode], wave_mode="none" if wm == "none" else "cide", wave_ch=wch,
                                   faithful=(a.get("port", "enhanced") == "faithful")).to(dev)
        model.load_state_dict(ck["state_dict"]); model.eval()
        ww = {"wave_window": a.get("wave_window", 48000)} if wm == "long" else {}
        ld = DM.spec_wave_loader(split, bs, False, workers, mode, **ww)
        def it():
            for b in ld:
                yield model(b["spec"].to(dev), b["wave"][:, :wch].to(dev)).float() * md, b
        return it(), sum(p.numel() for p in model.parameters())
    from core.ckpt import load_run
    model, dmode, nch, kind, poses, ck = load_run(str(run_dir), DM, "best", dev); md = a.get("max_depth", 10.0)
    assert (a.get("pair_feat") or "none") == "none", "plain-input checkpoints only"
    ld = (DM.wave_loader if kind == "wave" else DM.loader)(split, bs, False, workers, dmode)
    def it():
        for b in ld:
            x = b["wave" if kind == "wave" else "spec"][:, :nch].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                P = model(x, view_poses=poses) if poses is not None else model(x)
            yield P.float() * md, b
    return it(), sum(p.numel() for p in model.parameters())


def archive(data, split, run):
    if split != "test":
        return None
    for f in ("compare.json", "compare_eco.json"):
        p = CKPT_ROOT / DIRS[data] / f
        if p.exists():
            j = json.loads(p.read_text())
            if isinstance(j.get(run), dict) and "MAE" in j[run]:
                return float(j[run]["MAE"])
    return None


def write(data, split, name, rows, samples, extra, arch):
    r = np.concatenate(rows); assert np.isfinite(r).all() and len(r) == len(samples), (r.shape, len(samples))
    mean = dict(zip(KEYS, r.mean(0).tolist())); sc = np.array([s for s, _ in samples])
    d = {"data": data, "split": split, "run": name, "n": len(r), "mean_m": mean,
         "bands_m": {"inside_11deg": mean["mae"] - mean["w1_11deg"], "11_45deg": mean["w1_11deg"] - mean["w1_45deg"],
                     "45_90deg": mean["w1_45deg"] - mean["w1_90deg"], "90deg_image": mean["w1_90deg"] - mean["w1_image"],
                     "range_content": mean["w1_image"]},
         "per_scene": {s: dict(zip(KEYS, r[sc == s].mean(0).tolist())) for s in sorted(set(sc))}, **extra}
    ok = True
    if arch is not None:
        d["archived_mae_m"] = arch; d["gate_abs_diff_m"] = abs(arch - mean["mae"]); ok = d["gate_abs_diff_m"] <= GATE_M
    d["status"] = ("VALID" if ok else "INVALID") if arch is not None else "NO_ARCHIVE"
    (HERE / "results").mkdir(exist_ok=True); out = Path(os.environ["DIAG_OUT"]); out.mkdir(parents=True, exist_ok=True)
    stem = f"{data}_{split}_{name}"
    (HERE / "results" / f"{stem}{'' if ok else '_INVALID'}.json").write_text(json.dumps(d, indent=1) + "\n")
    np.savez_compressed(out / f"{stem}.npz", values=r, keys=np.array(KEYS), scene=sc, front=np.array([f for _, f in samples]))
    print(stem, d["status"], f"n {len(r)} mae {mean['mae']:.4f}", {k: round(v, 4) for k, v in d["bands_m"].items()},
          f"gt_image {mean['gt_image']:.4f} gt_90 {mean['gt_90deg']:.4f}", flush=True)
    return ok


class DepthOnly(torch.utils.data.Dataset):
    def __init__(self, DM, samples): self.DM, self.s = DM, samples
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        sc, f = self.s[i]
        d, m = (self.DM._load_depth(sc, f) if self.DM.__name__ == "data_mp3d"
                else self.DM._load_depth(f"{self.DM.ROOT}/{sc}/erp_depth/erp_depth_{f:03d}.npy"))
        return d, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=DIRS, required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--controls", action="store_true")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); dev = "cuda"
    os.environ["DATA_MODULE"] = {"replica": "data_0422", "mp3d": "data_mp3d"}[a.data]
    from core.data import get_data_module
    from core.metrics import cos_lat
    DM = get_data_module(); bs = int(os.environ.get("EVAL_BS", 8)); good = True
    wl = cos_lat(256, dev).view(1, 1, -1, 1)
    for run in a.runs:
        t0 = time.time()
        with torch.no_grad():
            it, npar = predictor(CKPT_ROOT / DIRS[a.data] / run, DM, a.split, bs, dev, a.workers)
            keep = a.controls and run == "oaa_r8_fin"; rows, P_all, G_all, M_all, n = [], [], [], [], 0
            for P, b in it:
                G = b["depth"].to(dev) * 10.0; m = b["mask"].to(dev)
                rows.append(measure(P, G, m, wl * m)); n += len(P)
                if keep: P_all.append(P.cpu()); G_all.append(G.cpu()); M_all.append(m.cpu().bool())
                if a.limit and n >= a.limit: break
            samples = list((DM.RotSet if hasattr(DM, "RotSet") else type(DM.loader(a.split, 1, False, 0, "r8").dataset))(a.split, "r8").samples)[:n]
            arch = None if a.limit else archive(a.data, a.split, run)
            good &= write(a.data, a.split, run, rows, samples, {"params": npar, "seconds": time.time() - t0}, arch)
            if keep:
                P_all, G_all, M_all = map(torch.cat, (P_all, G_all, M_all)); pos = {s: i for i, s in enumerate(samples)}
                last = {}
                for s, f in samples: last.setdefault((s, f % 4), []).append(f)
                nxt = []
                for s, f in samples:
                    L = last[(s, f % 4)]; nxt.append(pos[(s, L[(L.index(f) + 1) % len(L)])])
                tr = list(type(DM.loader("train", 1, False, 0, "r8").dataset)("train", "r8").samples)[::1 if a.data == "replica" else 8]
                num = torch.zeros(1, 256, 512, dtype=torch.float64); den = torch.zeros_like(num)
                for d, mk in torch.utils.data.DataLoader(DepthOnly(DM, tr), 32, num_workers=a.workers):
                    num += (d.double() * mk).sum(0) * 10.0; den += mk.double().sum(0)
                mean_map = (num / den.clamp_min(1)).float().to(dev)[None]
                for name, pred in (("control_next_position", lambda i: P_all[[nxt[j] for j in i]].to(dev)),
                                   ("control_train_mean_map", lambda i: mean_map.expand(len(i), -1, -1, -1))):
                    rr = []
                    for k in range(0, n, bs):
                        i = list(range(k, min(n, k + bs))); G = G_all[i].to(dev); m = M_all[i].to(dev).float()
                        rr.append(measure(pred(i), G, m, wl * m))
                    write(a.data, a.split, name, rr, samples, {"of": run, "train_maps": len(tr)}, None)
        torch.cuda.empty_cache()
    if not good:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
