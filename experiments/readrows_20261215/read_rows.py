"""Row 7 readings from the column sums of coarse_readout.py. CPU."""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; D = Path(os.environ["ROWS_OUT"])
FAM = {"replica": ["oaa_r8_fin", "eco_r8_fin", "bat_r8_fin", "vit_r8_fin", "rn_r8_fin", "es_r8_fin"],
       "mp3d": ["oaa_r8_fin", "eco_r8", "bat_r8_fin", "vit_r8_fin", "rn_r8_fin", "es_r8_fin"]}

def summaries(s, area):
    """(N,512) column sums -> (N*4, 10): left-right, front-back, eight 45-degree offsets, seen from the four headings."""
    out = []
    for k in range(4):
        x, w = np.roll(s, 128 * k, 1), np.roll(area, 128 * k, 1)
        part = lambda c: np.divide(x[:, c].sum(1), w[:, c].sum(1), out=np.full(len(x), np.nan), where=w[:, c].sum(1) > 0)
        right, front = np.arange(512) >= 256, (np.arange(512) >= 128) & (np.arange(512) < 384)
        image = x.sum(1) / w.sum(1)
        out.append(np.stack([part(right) - part(~right), part(front) - part(~front)]
                            + [part(np.arange(512) // 64 == j) - image for j in range(8)], 1))
    return np.stack(out, 1)                                                 # N, 4, 10

def r2(y, p):
    y, p = y.reshape(-1, 10), p.reshape(-1, 10); bad = np.isnan(y) | np.isnan(p); y, p = np.where(bad, np.nan, y), np.where(bad, np.nan, p)
    v = 1 - np.nansum((y - p) ** 2, 0) / np.nansum((y - np.nanmean(y, 0)) ** 2, 0)
    return {"left_right": float(v[0]), "front_back": float(v[1]), "hemisphere": float(v[:2].mean()), "sector45": float(v[2:].mean()), "missing": int(bad.sum())}

def table(f, key="pred", idx=None):
    z = np.load(f); idx = slice(None) if idx is None else idx; sc = z["scene"][idx]
    y, p = summaries(z["gt"][idx], z["area"][idx]), summaries(z[key][idx], z["area"][idx])
    per = {s: r2(y[sc == s], p[sc == s]) for s in sorted(set(sc))}
    return {"mae_m": float(z["mae"][idx].mean()), **r2(y, p), "scene_median": {k: float(np.median([v[k] for v in per.values()])) for k in ("hemisphere", "sector45")}, "per_scene": per}

def main():
    import torch
    res = {}; g = torch.randperm(1200, generator=torch.Generator().manual_seed(0))[:250].numpy()
    gate = table(D / "cols_replica_val_geoF_ctrlw4_det_s0.npz", idx=g)
    ref = {"left_right": .962, "front_back": .962, "sector45": .910}; ok = all(abs(gate[k] - v) <= .005 for k, v in ref.items())
    res["gate_draft_250_val"] = {"passed": ok, **{k: gate[k] for k in ref}}
    for data, split in (("replica", "val"), ("replica", "test"), ("mp3d", "test")):
        t = {r: table(D / f"cols_{data}_{split}_{r}.npz") for r in FAM[data]}; o = D / f"cols_{data}_{split}_oaa_r8_fin.npz"
        for c in ("mean_map", "wrong"): t["control_" + c] = table(o, c)
        hold = [r for r in FAM[data] if t[r]["hemisphere"] >= .8 and t[r]["sector45"] >= .6]
        wrong = max(t["control_wrong"]["hemisphere"], t["control_wrong"]["sector45"])
        res[f"{data}_{split}"] = {"holds_for": hold, "claim_kept": len(hold) >= 5 and wrong <= .3, "runs": t}
        print(data, split, "holds", len(hold), "of 6; wrong echo max", round(wrong, 3), "kept", res[f"{data}_{split}"]["claim_kept"])
        for r, v in t.items(): print(f"   {r:18s} MAE {v['mae_m']:.4f} hemi {v['hemisphere']:.3f} (LR {v['left_right']:.3f} FB {v['front_back']:.3f}) sector {v['sector45']:.3f} | scene median {v['scene_median']['hemisphere']:.3f} / {v['scene_median']['sector45']:.3f} missing {v['missing']}")
    print("gate", res["gate_draft_250_val"]); (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"row7{'' if ok else '_INVALID'}.json").write_text(json.dumps(res, indent=1) + "\n")
    if not ok: raise SystemExit(3)

if __name__ == "__main__": main()
