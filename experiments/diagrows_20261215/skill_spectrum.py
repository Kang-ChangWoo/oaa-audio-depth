"""Row 3: skill over the train-mean depth map by azimuthal order, for stored checkpoints (eval only).
Band energies as in experiments/sph_20261214/azimuth_spectrum.py (registered T-D), here for six model families,
Replica test and MP3D test, with a wrong-echo control (prediction at the next position of the same scene).
  python experiments/diagrows_20261215/skill_spectrum.py --data replica|mp3d --runs RUN ... [--only-mean]
Gate: each run's table MAE within 0.002 m of diag_score.py's result for the same run -> else INVALID, exit 3."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from diag_score import CKPT_ROOT, DIRS, DepthOnly, predictor, archive
BANDS = {"m0": (0, 0), "m1": (1, 1), "m2-3": (2, 3), "m4-7": (4, 7), "m8-15": (8, 15), "m16+": (16, 256)}

def band_energy(err, w):                                        # err (N,1,256,512), w (256,) sums to 1
    W = err.shape[-1]; p = torch.fft.rfft(err[:, 0].double(), dim=-1).abs() ** 2 / W ** 2; p[..., 1:W // 2] *= 2
    e = (p * w[None, :, None]).sum(1)
    return torch.stack([e[:, lo:hi + 1].sum(1) for lo, hi in BANDS.values()], 1).cpu().numpy()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=0); a = ap.parse_args(); dev = "cuda"
    os.environ["DATA_MODULE"] = {"replica": "data_0422", "mp3d": "data_mp3d"}[a.data]
    from core.data import get_data_module
    from core.metrics import cos_lat
    DM = get_data_module(); out = Path(os.environ["DIAG_OUT"]); out.mkdir(parents=True, exist_ok=True); ok = True
    lat = cos_lat(256, dev).double(); w = lat / lat.sum(); samples = list(DM.RotSet("test", "r8").samples)
    mp = out / f"meanmap_{a.data}.pt"
    if not mp.exists():
        tr = list(DM.RotSet("train", "r8").samples)[::1 if a.data == "replica" else 8]
        num = torch.zeros(1, 256, 512, dtype=torch.float64); den = torch.zeros_like(num)
        for d, m in torch.utils.data.DataLoader(DepthOnly(DM, tr), 32, num_workers=8):
            num += (d.double() * m).sum(0) * 10; den += m.double().sum(0)
        torch.save((num / den.clamp_min(1)).float(), str(mp) + f".{os.getpid()}"); os.replace(str(mp) + f".{os.getpid()}", mp)
    mean_map = torch.load(mp).to(dev)[None]
    by = {}
    for s, f in samples: by.setdefault((s, f % 4), []).append(f)
    pos = {s: i for i, s in enumerate(samples)}
    nxt = np.array([pos[(s, by[(s, f % 4)][(by[(s, f % 4)].index(f) + 1) % len(by[(s, f % 4)])])] for s, f in samples])
    for run in a.runs:
        E, R, A, P_all, G_all, M_all = [], [], [], [], [], []; keep = run == "oaa_r8_fin"
        with torch.no_grad():
            it, _ = predictor(CKPT_ROOT / DIRS[a.data] / run, DM, "test", 8, dev, 8)
            for P, b in it:
                G = b["depth"].to(dev) * 10; m = b["mask"].to(dev); ww = lat.view(1, 1, -1, 1) * m
                E.append(band_energy((P - G) * m, w)); R.append(band_energy((mean_map - G) * m, w))
                A.append((((P - G).abs() * ww).flatten(1).sum(1) / ww.flatten(1).sum(1)).cpu().numpy())
                if keep: P_all.append(P.cpu()); G_all.append(G.cpu()); M_all.append(m.cpu())
                if a.limit and len(A) * 8 >= a.limit: break
            if a.limit: print(run, "smoke ok", E[0].shape); continue
            E, R, A = map(np.concatenate, (E, R, A)); assert len(E) == len(samples) and np.isfinite(E).all()
            kw = {}
            if keep:
                P_all, G_all, M_all = map(torch.cat, (P_all, G_all, M_all))
                kw["wrong"] = np.concatenate([band_energy(((P_all[nxt[i:i + 8]] - G_all[i:i + 8]) * M_all[i:i + 8]).to(dev), w) for i in range(0, len(A), 8)])
        path, run = run, Path(run).name; rj = Path(os.environ.get("REF_JSON", "/nonexistent")) / f"{run}.json"
        ref = json.loads(rj.read_text())[run]["MAE"] if rj.exists() else json.loads((HERE / "results" / f"{a.data}_test_{run}.json").read_text())["mean_m"]["mae"] if (HERE / "results" / f"{a.data}_test_{run}.json").exists() else archive(a.data, "test", run)
        good = ref is None or abs(A.mean() - ref) <= 0.002; ok &= good
        np.savez_compressed(out / f"spec_{a.data}_{run}{'' if good else '_INVALID'}.npz", E=E, R=R, mae=A, scene=np.array([s for s, _ in samples]), **kw)
        print(run, ("NO_ARCHIVE" if ref is None else "VALID") if good else "INVALID", round(float(A.mean()), 4), flush=True)
    if not ok: raise SystemExit(3)

if __name__ == "__main__": main()
