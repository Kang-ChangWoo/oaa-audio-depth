"""Registered readings L1 / L2 of row 6. No GPU. L2 is written once the EchoDiffusion seed-1 file exists."""
import json, os
from pathlib import Path
import numpy as np
D = Path(os.environ["DIAG_OUT"]); HERE = Path(__file__).resolve().parent
def one(n):
    z = np.load(D / f"spec_replica_{n}.npz"); E, R, s = z["E"], z["R"], z["scene"]
    f = lambda q: (float(1 - E[q][:, :3].sum() / R[q][:, :3].sum()), float(1 - E[q][:, 3:].sum() / R[q][:, 3:].sum()))
    a = f(np.ones(len(s), bool)); sc = [f(s == x) for x in sorted(set(s))]
    return {"mae": float(z["mae"].mean()), "le3": a[0], "ge4": a[1], "holds": bool(a[0] > 0 and a[0] - a[1] >= .1 and all(x - y >= .1 for x, y in sc)),
            "per_scene_le3_ge4": {str(x): v for x, v in zip(sorted(set(s)), sc)}}, z
names = ["bat_r8_fin", "bat_r8_s0", "bat_r8_s1", "vit_r8_fin", "vit_r8_s0", "vit_r8_s1", "rn_r8_fin", "rn_r8_s0", "rn_r8_s2", "es_r8_fin", "es_r8_s1", "es_r8_s2"]
out = {"L1_runs": {n: one(n)[0] for n in names}}; out["L1_met"] = all(v["holds"] for v in out["L1_runs"].values())
if (D / "spec_replica_eco_r8_s1.npz").exists():
    p = {}
    for k, (o, e) in {"seed0": ("geoF_ctrlw4_det_s0", "eco_r8_fin"), "seed1": ("geoF_ctrlw4_det_s1", "eco_r8_s1")}.items():
        (a, za), (b, zb) = one(o), one(e); d = zb["mae"] - za["mae"]; i = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
        p[k] = {"oaa": a, "echodiffusion": b, "oaa_gain_m": float(d.mean()), "ci95_m": np.percentile(d[i].mean(1), [2.5, 97.5]).tolist(), "per_scene": {str(x): float(d[za["scene"] == x].mean()) for x in sorted(set(za["scene"]))}}
    g = [v["oaa_gain_m"] for v in p.values()]; out["L2"] = {**p, "mean_gain_m": float(np.mean(g)), "supported": bool(min(g) > 0 and np.mean(g) > 0.0183)}
(HERE / "results" / "readings_row6.json").write_text(json.dumps(out, indent=1) + "\n")
for n, v in out["L1_runs"].items(): print(n, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "per_scene_le3_ge4"})
print("L1_met", out["L1_met"]); print(json.dumps(out.get("L2"), indent=1))
