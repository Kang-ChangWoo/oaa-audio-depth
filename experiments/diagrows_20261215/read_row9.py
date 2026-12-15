"""Row 9 reading: the S criterion of row 3 on the ten stored OAA repeats, MP3D 8 channels, from the files row 4 wrote. No GPU."""
import json, os
from pathlib import Path
import numpy as np
D = Path(os.environ["DIAG_OUT"]); HERE = Path(__file__).resolve().parent
def one(n):
    z = np.load(D / f"spec_mp3d_{n}.npz"); E, R, s = z["E"], z["R"], z["scene"]
    f = lambda q: (float(1 - E[q][:, :3].sum() / R[q][:, :3].sum()), float(1 - E[q][:, 3:].sum() / R[q][:, 3:].sum()))
    a = f(np.ones(len(s), bool)); sc = {str(x): f(s == x) for x in sorted(set(s))}; k = sum(x - y >= .1 for x, y in sc.values())
    return {"mae": float(z["mae"].mean()), "le3": a[0], "ge4": a[1], "scenes_with_gap": k, "n_scenes": len(sc), "holds": bool(a[0] > 0 and a[0] - a[1] >= .1 and k >= 7), "per_scene_le3_ge4": sc}
rep = {f"s{i}": one(f"hop160_fin_r8_mp3d_s{i}") for i in range(10)}; oth = {n: one(n) for n in ("oaa_r8_fin", "oaa_r8_yf", "oaa_r8m_s1_s0")}
n = sum(v["holds"] for v in rep.values())
(HERE / "results" / "readings_row9.json").write_text(json.dumps({"repeats": rep, "other_stored_runs": oth, "n_hold": n, "met": n >= 8}, indent=1) + "\n")
for k, v in {**rep, **oth}.items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "per_scene_le3_ge4"})
print("n_hold", n, "met", n >= 8)
