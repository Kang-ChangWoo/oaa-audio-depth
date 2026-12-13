"""Gate tests with deliberately wrong values: a failed gate must stop with a non-zero exit code and mark
the result INVALID. CPU only:  python experiments/geoprior_20261208/test_layout_prior_gates.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
import layout_prior_audio_check as chk
import layout_prior_gate_recheck as recheck

RUN = "comparison_geoprior/geoF_ctrlw4_det_s0"


def main():
    arch = chk.archived_audio(RUN)
    assert arch is not None and len(arch) == 1200, "archived per-image val scores not found"
    tmp = Path(tempfile.mkdtemp())

    # 1. Exact archive passes; a 0.002 m shift of every image (mean off by 0.002 > 0.001) fails.
    assert chk.audio_gate(RUN, arch)["passed"]
    bad = chk.audio_gate(RUN, arch + 0.002)
    assert not bad["passed"] and abs(bad["abs_diff_m"] - 0.002) < 1e-9
    # 2. The statistic is the mean: a 0.5 m error on one image (mean moves 0.0004 m) passes and the
    #    per-image maximum is kept apart as a reference value.
    one = arch.copy(); one[0] += 0.5
    g = chk.audio_gate(RUN, one)
    assert g["passed"] and abs(g["reference_max_abs_per_image_diff_m"] - 0.5) < 1e-9
    # 3. Oracle gate: 0.2672 vs the archived 0.265060 fails; a missing archive fails.
    assert not chk.mean_gate("oracle", 0.2672, chk.ORACLE_64x128_ARCHIVED_M)["passed"]
    assert chk.mean_gate("oracle", 0.2655, chk.ORACLE_64x128_ARCHIVED_M)["passed"]
    assert not chk.audio_gate("comparison_geoprior/no_such_run", arch)["passed"]
    # 4. finish(): a failed gate exits non-zero, writes only the _INVALID file, status INVALID.
    try:
        chk.finish({"x": 1}, [bad], tmp / "r.json")
        raise AssertionError("finish() did not stop on a failed gate")
    except SystemExit as e:
        assert e.code not in (0, None)
    assert not (tmp / "r.json").exists()
    assert json.load(open(tmp / "r_INVALID.json"))["status"].startswith("INVALID")
    try:
        chk.finish({"x": 1}, [], tmp / "none.json")
        raise AssertionError("finish() accepted a result with no gate")
    except SystemExit as e:
        assert e.code not in (0, None)
    assert chk.finish({"x": 1}, [chk.audio_gate(RUN, arch)], tmp / "ok.json")["status"] == "VALID"
    assert json.load(open(tmp / "ok.json"))["status"] == "VALID"
    # 5. The stored-result re-check flags a shifted stored result.
    stored = {"oracle_prior": {"mae_m_64x128": 0.2672},
              "runs": {RUN: {"audio": {"per_image_mae_m": (arch + 0.002).tolist()}}}}
    assert [x["passed"] for x in recheck.gates_of(stored)] == [False, False]
    stored = {"runs": {RUN: {"audio": {"mae_m": float(arch.mean()) + 0.0005}}}}
    assert [x["passed"] for x in recheck.gates_of(stored)] == [True]
    print("all gate tests passed")


if __name__ == "__main__":
    main()
