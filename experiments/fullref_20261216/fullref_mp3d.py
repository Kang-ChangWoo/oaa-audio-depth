"""Recompute the registered MP3D skill rows on CPU using the full train mean.

Set MP3D_ROOT to the dataset, HB_READROWS to the column archive directory, and
HB_SPECTRA to the original row-3 per-image band-energy archive directory.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DIAG = HERE.parent / "diagrows_20261215"
sys.path[:0] = [str(REPO), str(DIAG)]
# The scorer imports diag_score, which requires CKPT_ROOT even for its helpers.
os.environ.setdefault("CKPT_ROOT", str(REPO))

import data_mp3d as mp3d
from core.metrics import cos_lat
from skill_spectrum import BANDS, band_energy

RUNS = {
    "OAA": "oaa_r8_fin",
    "EchoDiffusion": "eco_r8",
    "BatVision": "bat_r8_fin",
    "ViT": "vit_r8_fin",
    "ResNet": "rn_r8_fin",
    "EchoScan": "es_r8_fin",
}
CONTROL = "OAA wrong-position control"
DRAFT_OAA = {"le3": 0.486, "ge4": 0.028}
TOLERANCE = 0.002
GAP = 0.10


def depth_batches(samples, pool):
    for start in range(0, len(samples), 32):
        depth, mask = zip(*pool.map(lambda sample: mp3d._load_depth(*sample), samples[start:start + 32]))
        yield torch.stack(depth), torch.stack(mask)


def full_reference(train, test):
    num = torch.zeros((1, mp3d.H, mp3d.W), dtype=torch.float64)
    den = torch.zeros_like(num)
    lat = cos_lat(mp3d.H, "cpu").double()
    weight = lat / lat.sum()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for depth, mask in depth_batches(train, pool):
            num += (depth.double() * mask).sum(0) * 10
            den += mask.double().sum(0)
        mean_map = (num / den.clamp_min(1)).float()
        return np.concatenate([
            band_energy((mean_map - depth * 10) * mask, weight)
            for depth, mask in depth_batches(test, pool)
        ])


def load_run(run, scenes, cols_dir, spectra_dir):
    with np.load(cols_dir / f"cols_mp3d_test_{run}.npz") as cols:
        with np.load(spectra_dir / f"spec_mp3d_{run}.npz") as spec:
            if any(not np.array_equal(z["scene"], scenes) for z in (cols, spec)):
                raise ValueError(f"{run}: archive scene order differs from the MP3D test split")
            mae_diff = float(np.abs(cols["mae"] - spec["mae"]).mean())
            return spec["E"], spec["R"], mae_diff


def skill(error, reference):
    return {
        "le3": float(1 - error[:, :3].sum() / reference[:, :3].sum()),
        "ge4": float(1 - error[:, 3:].sum() / reference[:, 3:].sum()),
    }


def summarize(run, error, reference, old_reference, scenes, archived, control=False):
    expected_shape = (len(scenes), len(BANDS))
    if error.shape != expected_shape or not np.isfinite(error).all() or (error < 0).any():
        raise ValueError(f"{run}: invalid archived band energies")
    old_skill = skill(error, old_reference)
    if any(not np.isclose(value, archived[band], atol=1e-12, rtol=0) for band, value in old_skill.items()):
        raise ValueError(f"{run}: band energies do not reproduce the archived row-3 scores")
    pooled = skill(error, reference)
    gap = pooled["le3"] - pooled["ge4"]
    per_scene = {}
    for scene in np.unique(scenes):
        mask = scenes == scene
        scores = skill(error[mask], reference[mask])
        per_scene[scene] = {**scores, "gap": scores["le3"] - scores["ge4"]}
    n_pass = sum(scores["gap"] >= GAP for scores in per_scene.values())
    passes_s2 = pooled["le3"] > 0 and gap >= GAP and n_pass >= 7
    passes = passes_s2 and (control or n_pass == len(per_scene))
    archived_passes = archived["holds"] and (control or archived["scenes_with_gap"] == len(per_scene))
    return {
        "run": run, **pooled, "gap": gap, "scenes_with_gap": n_pass,
        "per_scene": per_scene, "passes_s2": passes_s2, "passes": passes,
        "archived": {**old_skill, "passes": archived_passes},
        "verdict_changed": passes != archived_passes,
    }


def report(rows, gate):
    changed = [name for name, row in rows.items() if row["verdict_changed"]]
    n_models = sum(rows[name]["passes"] for name in RUNS)
    control_verdict = "passes" if rows[CONTROL]["passes"] else "fails"
    lines = [
        "WIN: 1 | Full-reference MP3D skill recomputed | src: results/fullref_mp3d.json",
        "", "# MP3D test skill over the full train-mean depth map",
        "", "The OAA gate passed. The recomputed low- and high-band skills were "
        f'{gate["computed"]["le3"]:.6f} and {gate["computed"]["ge4"]:.6f}, within '
        "0.002 of the draft's 0.486 and 0.028.",
        "", "The pixelwise train mean uses all 28,800 training panoramas. Skill pools "
        "cosine-latitude-weighted squared-error energies over 3,600 test panoramas. "
        "The original row-3 band-energy archives supply model and wrong-position errors. "
        "The column archives supply scene order and per-image MAE cross-checks.",
        "", "| MP3D test, 8 channels[^archived] | Run | Orders 0–3 | Orders ≥4 | Gap ≥0.10 | Verdict |",
        "|---|---|---:|---:|---:|---|",
    ]
    for name, row in rows.items():
        verdict = "Pass" if row["passes"] else "Fail"
        lines.append(f'| {name} | `{row["run"]}` | {row["le3"]:.3f} | {row["ge4"]:.3f} | '
                     f'{row["scenes_with_gap"]}/9 scenes | {verdict} |')
    lines += [
        "", f"{n_models} of 6 selected models meet the draft criterion. The wrong-position "
        f"control {control_verdict} the registered S2 criterion.",
        "", f"Verdict changes affect {', '.join(changed)}." if changed else "No verdict changes.",
    ]
    old_values = [f'{name} {row["archived"]["le3"]:.3f} / {row["archived"]["ge4"]:.3f}' for name, row in rows.items()]
    lines += ["", "[^archived]: Archived-reference low / high skill (every eighth training panorama, "
              "all at heading index zero) was " + ", ".join(old_values) + "."]
    return "\n".join(lines) + "\n"


def main():
    os.environ["MP3D_ROOT"]  # Require the explicitly supplied dataset root.
    cols_dir = Path(os.environ["HB_READROWS"])
    spectra_dir = Path(os.environ["HB_SPECTRA"])
    torch.set_num_threads(1)
    train = mp3d.RotSet("train", "r8").samples
    test = mp3d.RotSet("test", "r8").samples
    scenes = np.array([scene for scene, _ in test])
    if (len(set(train)), len(set(test)), len(set(scenes))) != (28800, 3600, 9):
        raise ValueError("Expected 28,800 unique train panoramas and 3,600 unique test panoramas across nine scenes")

    print("Computing the full reference for the OAA gate", flush=True)
    reference = full_reference(train, test)
    oaa = RUNS["OAA"]
    oaa_error, oaa_old_reference, oaa_mae_diff = load_run(oaa, scenes, cols_dir, spectra_dir)
    computed = skill(oaa_error, reference)
    delta = {band: abs(computed[band] - value) for band, value in DRAFT_OAA.items()}
    passed = all(diff <= TOLERANCE for diff in delta.values())
    gate = {"passed": passed, "tolerance": TOLERANCE, "draft": DRAFT_OAA,
            "computed": computed, "absolute_difference": delta}
    print(f"OAA gate {'PASS' if passed else 'FAIL'} {json.dumps(gate)}", flush=True)
    if not passed:
        raise SystemExit(3)

    archived = json.loads((DIAG / "results" / "readings_row3.json").read_text())["mp3d"]
    rows, mae_diff = {}, {}
    for name, run in RUNS.items():
        error, old_reference, mae_diff[run] = (
            (oaa_error, oaa_old_reference, oaa_mae_diff) if run == oaa
            else load_run(run, scenes, cols_dir, spectra_dir)
        )
        rows[name] = summarize(run, error, reference, old_reference, scenes, archived["models"][run])
    with np.load(spectra_dir / f"spec_mp3d_{oaa}.npz") as spec:
        rows[CONTROL] = summarize(oaa, spec["wrong"], reference, oaa_old_reference,
                                  scenes, archived["wrong_echo_control"], control=True)

    result = {
        "train_panoramas": len(train), "test_panoramas": len(test), "test_scenes": len(set(scenes)),
        "scene_gap_threshold": GAP, "gate": gate, "rows": rows,
        "column_vs_spectrum_mean_absolute_per_image_mae_difference_m": mae_diff,
    }
    markdown = report(rows, gate)
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    (output / "fullref_mp3d.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "fullref_mp3d.md").write_text(markdown)
    print(markdown, end="")


if __name__ == "__main__":
    main()
