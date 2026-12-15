"""Registered readings K1-K3 of row 4. No GPU."""
import json, os
from pathlib import Path
import numpy as np
D = Path(os.environ["DIAG_OUT"]); HERE = Path(__file__).resolve().parent
def sk(n):
    z = np.load(D / f"spec_mp3d_{n}.npz"); E, R = z["E"], z["R"]
    return {"mae": float(z["mae"].mean()), "le3": float(1 - E[:, :3].sum() / R[:, :3].sum()), "ge4": float(1 - E[:, 3:].sum() / R[:, 3:].sum())}
rep = {f"s{i}": sk(f"hop160_fin_r8_mp3d_s{i}") for i in range(10)}; n = sum(v["le3"] >= 0.25 for v in rep.values())
mae = lambda r: np.load(D / f"mp3d_test_{r}.npz")["values"][:, 0]
gap = {m: float((mae(f"oaa_{m}_yf_s1") - mae(f"oaa_{m}_yf")).mean()) for m in ("cb", "fb", "fs", "ss")}; floor = max(abs(v) for v in gap.values())
out = {"K1_repeats": rep, "K1_n_reading": n, "K1_majority_reads": n >= 5, "published": sk("oaa_r8_fin"), "K2_seed1_minus_seed0_m": gap, "K2_floor_m": floor,
       "K2_margin_supported": {"4ch_vs_EchoDiffusion_0.0079": floor < 0.0079, "8ch_vs_EchoDiffusion_0.0105": floor < 0.0105}, "K3": {r: sk(r) for r in ("oaa_r8_yf", "oaa_r8m_s1_s0")}}
(HERE / "results" / "readings_row4.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))
