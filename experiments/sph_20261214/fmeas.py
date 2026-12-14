"""Extra arm F-meas for the sibling's frozen-token test T1 (`experiments/sphfield_20261214`).

Same frozen tokens, decoder, optimiser, schedule, seed and initial weights as arm F. The only trained-vs-fixed
difference: the ear's directional coefficients are NOT learned. They are set to the measured directional
power response of each ear (degree <= 2 part, per token frequency row) from `results/ear_response_sh.npz`,
placed at the physical head yaw of each heading slot (slot o looks at ERP azimuth -o * 90 deg, see
`results/yaw_sign_check.json`; the model's pose labels use +o * 90 deg).

  train:  python -m experiments.sph_20261214.fmeas train --arm Fmeas --epochs 11
  score:  python -m experiments.sph_20261214.fmeas score          (needs OUT_DIR and SIB_OUT_DIR)
  gates:  python -m experiments.sph_20261214.fmeas gates          (CPU, no data)
"""
import json, math, os, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ARM = "Fmeas"
SLOT_SIGN = -1.0                 # physical head yaw of slot o = SLOT_SIGN * o * 90 deg in ERP azimuth
ROW_HZ = 1500.0                  # one token frequency row = 16 STFT rows = 1.5 kHz (48 kHz, n_fft 512, 16 rows)
ROWS = 16


def _quadrature(n=64):
    s, w = np.polynomial.legendre.leggauss(n)
    az = (np.arange(2 * n) + 0.5) * (np.pi / n)
    r = np.sqrt(1 - s[:, None] ** 2)
    v = np.stack((r * np.cos(az), r * np.sin(az), s[:, None] + 0 * az), -1)   # head frame
    return v.reshape(-1, 3), np.repeat(w / (4 * n), 2 * n)


def measured_coeffs():
    """(2 ears, 16 rows, 9): degree <= 2 N3D coefficients of each ear's band-mean directional power
    response in the head frame (x front, y left, z up), each normalised to sphere mean 1."""
    from experiments.ambi_20261213.sh import beam_matrix
    z = np.load(HERE / "results" / "ear_response_sh.npz")
    G, freqs = z["G"][:, :36, :].astype(np.complex128), z["freqs"]
    v, w = _quadrature()
    y5, y2 = beam_matrix(v, 5, "N3D"), beam_matrix(v, 2, "N3D")
    out = np.zeros((2, ROWS, 9))
    for r in range(ROWS):
        sel = (freqs >= r * ROW_HZ) & (freqs < (r + 1) * ROW_HZ)
        power = (np.abs(np.einsum("qn,fne->fqe", y5, G[sel])) ** 2).mean(0)            # (directions, ear)
        c = np.einsum("q,qo,qe->eo", w, y2, power)
        out[:, r] = c / c[:, :1]
    return out


def physical_basis(height, width, poses):
    """(rays, observations, 9): N3D harmonics of each ray in the head frame of each observation's slot."""
    from experiments.ambi_20261213.sh import beam_matrix
    from model.oaa import _dir_pe, _yaw_rot_inv
    d = _dir_pe(height, width, "cpu")[:, :3].double()
    cols = []
    for yaw, _ in poses:
        slot = round(yaw / (math.pi / 2)) % 4
        loc = _yaw_rot_inv(d, SLOT_SIGN * slot * math.pi / 2).numpy()                # (right, up, front)
        loc /= np.linalg.norm(loc, axis=-1, keepdims=True)
        cols.append(beam_matrix(np.stack((loc[:, 2], -loc[:, 0], loc[:, 1]), -1), 2, "N3D"))
    return torch.from_numpy(np.stack(cols, 1)).float()


def gates():
    """Checks that need no training. Any failure -> exit 3."""
    c = measured_coeffs()
    rows = slice(1, 5)                                              # 1.5-7.5 kHz, inside the fitted band
    left_y, right_y = c[0, rows, 1], c[1, rows, 1]                  # ACN 1 = y (left) dipole
    yaw = json.loads((HERE / "results" / "yaw_sign_check.json").read_text())["corr_ILD_vs_left_nearness"]
    ref = yaw["slot0"]["dataset_sign_yaw_flip"]
    record = {
        "left_ear_y_dipole_rows_1_4": [float(x) for x in left_y],
        "right_ear_y_dipole_rows_1_4": [float(x) for x in right_y],
        "ears_point_to_their_own_side": bool((left_y > 0).all() and (right_y < 0).all()),
        "yaw_sign_slots_1_3_agree_with_slot_0": bool(all(
            yaw[s]["dataset_sign_yaw_flip"] * ref > 0 and yaw[s]["model_POSES_sign"] * ref < 0
            for s in ("slot1", "slot3"))),
        "coefficients_finite": bool(np.isfinite(c).all()),
        "non_omni_rms_by_row_left": [float(np.sqrt((c[0, r, 1:] ** 2).sum())) for r in range(ROWS)],
    }
    record["passed"] = bool(record["ears_point_to_their_own_side"] and record["coefficients_finite"]
                            and record["yaw_sign_slots_1_3_agree_with_slot_0"])
    return record


def make_readout(dm, args, arm):
    from experiments.sphfield_20261214 import readout as sib
    if arm != ARM:
        return sib.make_readout(dm, args, arm)
    ro = sib.make_readout(dm, args, "F")                            # same RNG draws as F: identical initial weights
    sp = ro.spherical
    learned = sp.coeffs
    fixed = torch.from_numpy(measured_coeffs()).float()
    assert fixed.shape == learned.shape, (fixed.shape, learned.shape)
    fixed = fixed * (1 / math.sqrt(len(ro.poses) * ROWS * 9)) / fixed.square().mean().sqrt()   # RMS = F's init std
    del sp.coeffs, sp.basis, sp.shift_basis
    sp.register_buffer("coeffs", fixed)                             # stored with the weights; not trained
    sp.register_buffer("basis", physical_basis(ro.height, ro.width, ro.poses), persistent=False)
    return ro


def _patch(module):
    module.ARMS = tuple(module.ARMS) + (ARM,)
    module.make_readout = make_readout


def train():
    from experiments.sphfield_20261214 import train_readout
    g = gates()
    if not g["passed"]:
        print(json.dumps(g, indent=1)); raise SystemExit(3)
    _patch(train_readout)
    train_readout.main()


def score():
    """Score F-meas against the sibling's stored arms on test and val with the sibling's scorer, then apply
    the registered readings M1 / M2. Any gate failure -> <name>_INVALID.json and exit 3."""
    from experiments.sphfield_20261214 import score_readout as sc, readout as sib
    _patch(sc)
    res = HERE / "results"
    g = gates()
    device = os.environ.get("SCORE_DEVICE", "cuda")
    frozen, dm, args, digest = sib.load_reference(device)
    ref = sc.reference_gate(frozen, dm, args, digest, device)       # exits 3 itself on failure
    mine, sib_out = os.environ["OUT_DIR"], os.environ["SIB_OUT_DIR"]
    scored = {}
    for arm in (ARM, "F", "Fbrand", "G"):
        os.environ["OUT_DIR"] = mine if arm == ARM else sib_out
        scored[arm] = sc.score_arm(sc.run_name(arm), frozen, dm, args, digest, device)
    os.environ["OUT_DIR"] = mine
    a, sa = scored[ARM]
    out = {"arm": ARM, "gates": g, "reference_gate": ref, "runs": {k: v[0] for k, v in scored.items()},
           "difference": "other arm minus F-meas in metres (positive favours F-meas)", "pairs": {}}
    stored = {"F": "pair_G__F.json", "Fbrand": "pair_Fbrand__F.json", "G": "pair_G__F.json"}
    rescoring = {}
    for other in ("F", "Fbrand", "G"):
        b, sb = scored[other]
        cmp_ = sc.paired_results(b, a, sb, sa)                      # runA = other, runB = F-meas
        t = cmp_["test"]
        gain, low, high = t["mean_diff_m"], t["ci95_m"][0], t["ci95_m"][1]
        scenes = [s["mean_diff_m"] for s in t["per_scene"].values()]
        cmp_["fmeas_better_by_rule"] = bool(gain > 0.014 and low > 0.010 and all(x > 0 for x in scenes))
        cmp_["other_better_by_rule"] = bool(-gain > 0.014 and -high > 0.010 and all(x < 0 for x in scenes))
        out["pairs"][other] = cmp_
        f = HERE.parent / "sphfield_20261214" / "results" / stored[other]
        if f.exists():                                              # sibling's own score of the same weights
            j = json.loads(f.read_text())
            side = "runA" if j["runA"]["arm"] == other else "runB"
            rescoring[other] = abs(j[side]["splits"]["test"]["mae_m"] - b["splits"]["test"]["mae_m"])
    out["rescoring_abs_diff_vs_sibling_m"] = rescoring
    out["readings"] = {
        "M1_measured_structure_beats_random_basis": out["pairs"]["Fbrand"]["fmeas_better_by_rule"],
        "M2_vs_learned_F": ("fixed measured better" if out["pairs"]["F"]["fmeas_better_by_rule"] else
                            "learned better" if out["pairs"]["F"]["other_better_by_rule"] else "no supported difference"),
        "vs_G_descriptive": ("F-meas better" if out["pairs"]["G"]["fmeas_better_by_rule"] else
                             "G better" if out["pairs"]["G"]["other_better_by_rule"] else "no supported difference"),
    }
    ok = g["passed"] and ref["passed"] and all(v <= 0.001 for v in rescoring.values())
    out["status"] = "VALID" if ok else "INVALID"
    name = "fmeas_T1.json" if ok else "fmeas_T1_INVALID.json"
    (res / name).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    brief = {k: {"test_mae_m": v[0]["splits"]["test"]["mae_m"], "val_mae_m": v[0]["splits"]["val"]["mae_m"],
                 "test_per_scene": {s: round(x["mae_m"], 4) for s, x in v[0]["splits"]["test"]["per_scene"].items()}}
             for k, v in scored.items()}
    print(json.dumps({"status": out["status"], "scores": brief, "readings": out["readings"],
                      "pairs_test": {k: {"gain_m": v["test"]["mean_diff_m"], "ci95_m": v["test"]["ci95_m"],
                                         "per_scene": {s: round(x["mean_diff_m"], 4) for s, x in v["test"]["per_scene"].items()}}
                                     for k, v in out["pairs"].items()}}, indent=1))
    if not ok:
        raise SystemExit(3)


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "gates":
        print(json.dumps(gates(), indent=1))
    else:
        {"train": train, "score": score}[mode]()
