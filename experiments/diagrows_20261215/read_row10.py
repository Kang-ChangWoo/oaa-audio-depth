"""Row 10 reading (L3): the MP3D S criterion of row 3 on seed 1 of BatVision and EchoScan, 8 channels. No GPU."""
import json, os
from pathlib import Path
import numpy as np
D = Path(os.environ["DIAG_OUT"]); HERE = Path(__file__).resolve().parent
def one(n):
    z = np.load(D / f"spec_mp3d_{n}.npz"); E, R, s = z["E"], z["R"], z["scene"]
    f = lambda q: (float(1 - E[q][:, :3].sum() / R[q][:, :3].sum()), float(1 - E[q][:, 3:].sum() / R[q][:, 3:].sum()))
    a = f(np.ones(len(s), bool)); sc = {str(x): f(s == x) for x in sorted(set(s))}; k = sum(x - y >= .1 for x, y in sc.values())
    return {"mae": float(z["mae"].mean()), "le3": a[0], "ge4": a[1], "scenes_with_gap": k, "n_scenes": len(sc), "holds": bool(a[0] > 0 and a[0] - a[1] >= .1 and k >= 7), "per_scene_le3_ge4": sc}
r = {n: one(n) for p in ("bat", "es", "vit", "rn") for n in (f"{p}_r8_fin", f"{p}_r8_s1") if (D / f"spec_mp3d_{n}.npz").exists()}
met = all(r[n]["holds"] for n in ("bat_r8_s1", "es_r8_s1"))
(HERE / "results" / "readings_row10.json").write_text(json.dumps({"runs": r, "L3_met": met}, indent=1) + "\n")
for n, v in r.items(): print(n, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k != "per_scene_le3_ge4"}, "gaps", [round(x - y, 2) for x, y in v["per_scene_le3_ge4"].values()])
print("L3_met", met)
