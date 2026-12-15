"""Registered readings S1-S3 of row 3 from the per-image band energies. No GPU."""
import json, os
from pathlib import Path
import numpy as np
D = Path(os.environ["DIAG_OUT"]); HERE = Path(__file__).resolve().parent
FAM = {"replica": ["oaa_r8_fin", "eco_r8_fin", "bat_r8_fin", "vit_r8_fin", "rn_r8_fin", "es_r8_fin"],
       "mp3d": ["oaa_r8_fin", "eco_r8", "bat_r8_fin", "vit_r8_fin", "rn_r8_fin", "es_r8_fin"]}
B = ["m0", "m1", "m2-3", "m4-7", "m8-15", "m16+"]; NEED = {"replica": 3, "mp3d": 7}
def sk(E, R): return {"by_band": dict(zip(B, (1 - E.sum(0) / R.sum(0)).tolist())), "le3": float(1 - E[:, :3].sum() / R[:, :3].sum()),
                      "ge4": float(1 - E[:, 3:].sum() / R[:, 3:].sum()), "error_share_by_band": dict(zip(B, (E.sum(0) / E.sum()).tolist()))}
def one(E, R, sc, data):
    t = sk(E, R); per = {s: sk(E[sc == s], R[sc == s]) for s in sorted(set(sc.tolist()))}
    n = sum(v["le3"] - v["ge4"] >= 0.10 for v in per.values()); g = t["le3"] - t["ge4"]
    return {**t, "gap": g, "scenes_with_gap": n, "n_scenes": len(per), "per_scene": {s: [v["le3"], v["ge4"]] for s, v in per.items()},
            "holds": bool(g >= 0.10 and t["le3"] > 0 and n >= NEED[data])}
out = {}
for data in FAM:
    z = {r: np.load(D / f"spec_{data}_{r}.npz") for r in FAM[data] + ["oaa_r2_fin", "bat_r2_fin"]}
    t = {r: one(v["E"], v["R"], v["scene"], data) for r, v in z.items()}; o = z["oaa_r8_fin"]
    c = one(o["wrong"], o["R"], o["scene"], data)
    gain = {m: {k: t[f"{m}_r8_fin"][k] - t[f"{m}_r2_fin"][k] for k in ("le3", "ge4")} for m in ("oaa", "bat")}
    out[data] = {"models": t, "wrong_echo_control": c, "n_hold": sum(t[r]["holds"] for r in FAM[data]),
                 "S_met": bool(sum(t[r]["holds"] for r in FAM[data]) >= 5 and not c["holds"]),
                 "skill_gain_2_to_8_channels": gain, "S3_met": all(v["le3"] > v["ge4"] and v["le3"] > 0 for v in gain.values())}
(HERE / "results" / "readings_row3.json").write_text(json.dumps(out, indent=1) + "\n")
for d, v in out.items():
    print(d, "n_hold", v["n_hold"], "S_met", v["S_met"], "S3_met", v["S3_met"], {m: {k: round(x, 3) for k, x in g.items()} for m, g in v["skill_gain_2_to_8_channels"].items()})
    for r, t in list(v["models"].items()) + [("WRONG ECHO", v["wrong_echo_control"])]:
        print("  ", r, "le3 %.3f ge4 %.3f" % (t["le3"], t["ge4"]), [round(x, 2) for x in t["by_band"].values()], "share", [round(x, 2) for x in t["error_share_by_band"].values()], f"scenes {t['scenes_with_gap']}/{t['n_scenes']}", t["holds"])
