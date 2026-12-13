"""Re-judge the registered sanity gates from STORED result files (no model is run).

Used for results written before the scorers enforced the gates, and for runs whose process was already
past import when the check was added. Statistic and tolerance are the registered ones (mean, 0.001 m).
Writes results/layout_prior_gates_recheck.json; exits 3 if any gate fails.

  python experiments/geoprior_20261208/layout_prior_gate_recheck.py results/<file>.json [...]
"""
import json, sys
from pathlib import Path
import numpy as np
import layout_prior_audio_check as chk


def gates_of(result):
    gates = []
    coarse = result.get("oracle_prior", {}).get("mae_m_64x128")
    if coarse is not None:
        gates.append(chk.mean_gate("oracle kNN prior at 64x128 reproduces the archived score",
                                   coarse, chk.ORACLE_64x128_ARCHIVED_M))
    for rd, r in result["runs"].items():
        per = r["audio"].get("per_image_mae_m")
        if per is not None:
            gates.append(chk.audio_gate(rd, np.asarray(per, dtype=np.float64)))
        else:                                   # only the mean was stored: enough for the registered statistic
            arch = chk.archived_audio(rd)
            gates.append(chk.mean_gate(f"audio model {Path(rd).name} reproduces its archived val score",
                                       r["audio"]["mae_m"], None if arch is None else arch.mean()))
    return gates


def main():
    out, ok = {}, True
    for name in sys.argv[1:]:
        path = Path(name) if Path(name).exists() else chk.HERE / name
        gates = gates_of(json.load(open(path)))
        passed = bool(gates) and all(g["passed"] for g in gates)
        out[path.name] = {"status": "VALID" if passed else "INVALID", "gates": gates}
        ok &= passed
    dst = chk.HERE / "results" / "layout_prior_gates_recheck.json"
    merged = json.load(open(dst)) if dst.exists() else {}
    merged.update(out)
    dst.write_text(json.dumps(merged, indent=1, allow_nan=False) + "\n")
    print(json.dumps(out, indent=1))
    if not ok:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
