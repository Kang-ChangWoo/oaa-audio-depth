"""Row 7: coarse direction summaries (hemisphere contrasts, 45-degree sector offsets) of stored checkpoints, eval only.
  python experiments/readrows_20261215/coarse_readout.py --data replica|mp3d --split val|test --runs RUN ...
Column sums per image go to $ROWS_OUT; read_rows.py turns them into R2 tables."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "diagrows_20261215")]
from diag_score import CKPT_ROOT, DIRS, GATE_M, archive, predictor
sys.path.append(str(CKPT_ROOT))            # last: only for aug3dio, which data_mp3d imports and the public clone lacks (disabled here)

def columns(x, w):
    return (x * w).sum((1, 2)).double().cpu().numpy()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--runs", nargs="+", required=True); a = ap.parse_args(); dev = "cuda"; ok = True
    os.environ["DATA_MODULE"] = {"replica": "data_0422", "mp3d": "data_mp3d"}[a.data]
    from core.data import get_data_module
    from core.metrics import cos_lat
    DM = get_data_module(); samples = list(DM.RotSet(a.split, "r8").samples); out = Path(os.environ["ROWS_OUT"]); out.mkdir(parents=True, exist_ok=True)
    lat = cos_lat(256, dev).view(1, 1, -1, 1); mean_map = torch.load(os.environ["MEANMAP_DIR"] + f"/meanmap_{a.data}.pt", map_location=dev).float()[None]
    by = {}
    for s, f in samples: by.setdefault((s, f % 4), []).append(f)
    pos = {s: i for i, s in enumerate(samples)}
    nxt = [pos[(s, by[(s, f % 4)][(by[(s, f % 4)].index(f) + 1) % len(by[(s, f % 4)])])] for s, f in samples]
    for run in a.runs:
        name = Path(run).name; path = CKPT_ROOT / (run if "/" in run else f"{DIRS[a.data]}/{run}"); keep = name == "oaa_r8_fin"
        got = {k: [] for k in ("area", "gt", "pred", "mean_map", "wrong")}; mae, dense, ids = [], [], []
        with torch.no_grad():
            it, _ = predictor(path, DM, a.split, 8, dev, 8)
            for P, b in it:
                G = b["depth"].to(dev) * 10; w = lat * b["mask"].to(dev); ids += [int(i) for i in b["idx"]] if "idx" in b else list(range(len(ids), len(ids) + len(G)))  # waveform loader: unshuffled, no idx
                got["area"].append(w.sum((1, 2)).double().cpu().numpy()); got["gt"].append(columns(G, w)); got["pred"].append(columns(P, w))
                got["mean_map"].append(columns(mean_map.expand_as(G), w))
                mae.append((((P - G).abs() * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-6)).double().cpu().numpy())
                if keep: dense.append(P.half().cpu())
            assert ids == list(range(len(samples))), "sample order"
            if keep:                                                       # second pass over targets for the wrong-echo control
                dense = torch.cat(dense); i = 0
                for b in DM.loader(a.split, 8, False, 8, "r8"):
                    n = len(b["idx"]); w = lat * b["mask"].to(dev)
                    got["wrong"].append(columns(dense[nxt[i:i + n]].to(dev).float(), w)); i += n
        mae = np.concatenate(mae); arch = archive(a.data, a.split, name); prev = HERE.parent / "diagrows_20261215" / "results" / f"{a.data}_{a.split}_{name}.json"
        if arch is None and prev.exists(): arch = json.loads(prev.read_text())["mean_m"]["mae"]
        good = arch is None or abs(mae.mean() - arch) <= GATE_M; ok &= good
        np.savez_compressed(out / f"cols_{a.data}_{a.split}_{name}{'' if good else '_INVALID'}.npz", mae=mae, scene=np.array([s for s, _ in samples]),
                            archive=np.nan if arch is None else arch, **{k: np.concatenate(v) for k, v in got.items() if v})
        print(a.data, a.split, name, "VALID" if good and arch is not None else "NO_ARCHIVE" if good else "INVALID", round(float(mae.mean()), 4), flush=True)
    if not ok: raise SystemExit(3)

if __name__ == "__main__": main()
