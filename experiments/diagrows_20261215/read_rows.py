"""Apply the registered readings of README.md to results/*.json and the per-image files. No GPU."""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; R = HERE / "results"; D = Path(os.environ["DIAG_OUT"])
FAM = {"replica": ["oaa_r8_fin", "eco_r8_fin", "bat_r8_fin", "vit_r8_fin", "rn_r8_fin", "es_r8_fin"],
       "mp3d": ["oaa_r8_fin", "eco_r8", "bat_r8_fin", "vit_r8_fin", "rn_r8_fin", "es_r8_fin"]}
FLOOR = 0.014


def load(stem):
    if (R / f"{stem}_INVALID.json").exists(): raise SystemExit(f"INVALID input {stem}")
    return json.loads((R / f"{stem}.json").read_text())


def pattern(j):
    m, b = j["mean_m"], j["bands_m"]; mid = b["11_45deg"] + b["45_90deg"]
    c = {"inside_11deg_le_10pct": b["inside_11deg"] <= 0.10 * m["mae"],
         "gt_image_distribution_gain_le_10pct": 1 - m["gt_image"] / m["mae"] <= 0.10,
         "mid_band_largest_placement_band": mid > b["inside_11deg"] and mid > b["90deg_image"]}
    return {"mae": m["mae"], "share_inside_11": b["inside_11deg"] / m["mae"], "share_11_90": mid / m["mae"],
            "share_90_image": b["90deg_image"] / m["mae"], "share_range_content": b["range_content"] / m["mae"],
            "gain_gt_image": 1 - m["gt_image"] / m["mae"], "gain_gt_90deg": 1 - m["gt_90deg"] / m["mae"],
            "conditions": c, "holds": all(c.values())}


def pair(data, split, phys, label):
    a, b = (np.load(D / f"{data}_{split}_{r}.npz") for r in (label, phys))
    assert (a["scene"] == b["scene"]).all() and (a["front"] == b["front"]).all()
    A, B = a["values"], b["values"]; d = A[:, 0] - B[:, 0]                          # positive: physical labels better
    mid = (A[:, 1] - A[:, 3]) - (B[:, 1] - B[:, 3])
    idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    return {"label_sign_mae": float(A[:, 0].mean()), "physical_mae": float(B[:, 0].mean()), "gain_physical_m": float(d.mean()),
            "ci95_m": np.percentile(d[idx].mean(1), [2.5, 97.5]).tolist(), "gain_11_90_band_m": float(mid.mean()),
            "per_scene": {s: float(d[a["scene"] == s].mean()) for s in sorted(set(a["scene"].tolist()))}}


out = {"row1": {}, "row2": {}}
for data, split in (("replica", "test"), ("replica", "val"), ("mp3d", "test")):
    t = {r: pattern(load(f"{data}_{split}_{r}")) for r in FAM[data] + ["control_next_position", "control_train_mean_map"]}
    out["row1"][f"{data}_{split}"] = {"models": t, "n_hold": sum(t[r]["holds"] for r in FAM[data]), "of": 6}
out["G1_replica_test"] = out["row1"]["replica_test"]["n_hold"] >= 5
out["G2_mp3d_test"] = out["row1"]["mp3d_test"]["n_hold"] >= 5
out["C_control_shares_pattern"] = {k: {c: v["models"][c]["holds"] for c in ("control_next_position", "control_train_mean_map")} for k, v in out["row1"].items()}
for split in ("test", "val"):
    out["row2"][f"replica_r8_{split}"] = pair("replica", split, "oaa_r8_yawflip", "oaa_r8_fin")
MODES = ["al", "ar", "cb", "fr", "fs", "ss"]
for m in MODES + ["fb"]:
    out["row2"][f"mp3d_{m}"] = pair("mp3d", "test", f"oaa_{m}_yf", f"oaa_{m}_noyf")
p = out["row2"]["replica_r8_test"]; s = list(p["per_scene"].values()); g = p["gain_physical_m"]
strict = lambda g, lo, hi, s: (g > FLOOR and lo > 0.010 and min(s) > 0) or (g < -FLOOR and hi < -0.010 and max(s) < 0)
out["H1_replica_supported_difference"] = bool(strict(g, *p["ci95_m"], s))
gs = np.array([out["row2"][f"mp3d_{m}"]["gain_physical_m"] for m in MODES]); nul = abs(out["row2"]["mp3d_fb"]["gain_physical_m"])
out["H2_mp3d"] = {"gains_m": dict(zip(MODES, gs.tolist())), "mean_m": float(gs.mean()), "null_pair_fb_abs_m": nul,
                  "verdict": ("physical labels better" if (gs > 0).sum() >= 5 and gs.mean() > nul else
                              "dataset-opposite labels better" if (gs < 0).sum() >= 5 and -gs.mean() > nul else "no supported effect")}
(R / "readings.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))
