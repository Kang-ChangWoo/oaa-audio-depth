"""Score registered last weights with the Ambisonic/Geoprior scoring harness."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
    __package__ = "experiments.sphfield_20261214"

import torch

from experiments.ambi_20261213.score_pair import compare, score_split

from .readout import ARMS, DepthModel, load_reference, make_readout
from .train_readout import run_name

RESULTS = HERE / "results"
TEST_TOLERANCE_M = 0.001


def write_report(name, record):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    # Concurrent comparisons use distinct temp files and publish complete JSON.
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temp.replace(path)
    print(path, flush=True)


def timed_score(model, dm, poses, args, split, device):
    start = time.perf_counter()
    result, samples = score_split(model, dm, "r8", 8, poses, args, split, device)
    if set(Counter(scene for scene, _ in samples).values()) != {400}:
        raise RuntimeError(f"incomplete Replica off3 {split} scenes")
    return result, samples, time.perf_counter() - start


def reference_gate(frozen, dm, args, digest, device):
    archive = Path(os.environ["REF_CKPT"]).parent
    stored = json.loads((archive / "perimage_test_best.json").read_text())
    result, _, seconds = timed_score(frozen, dm, frozen.poses, args, "test", device)
    if stored["idx"] != result["idx"] or stored["n"] != result["n"]:
        raise SystemExit(3)
    observed, expected = result["mae_m"], stored["mae_m"]
    error = abs(observed - expected)
    print(f"reference gate: test {observed:.6f} m, stored {expected:.6f} m, "
          f"difference {error:.6f} m in {seconds:.1f} s", flush=True)
    record = {"run": args["run_name"], "checkpoint_sha256": digest, "device": device,
              "test_mae_m": observed, "stored_test_mae_m": expected, "abs_diff_m": error,
              "tolerance_m": TEST_TOLERANCE_M, "n": result["n"], "seconds": seconds,
              "target_sha256": result["target_sha256"], "passed": error <= TEST_TOLERANCE_M}
    if not record["passed"]:
        write_report("reference_gate.json", record)
        raise SystemExit(3)
    val = json.loads((archive / "perimage_val_best.json").read_text())
    seed1_file = (HERE.parent / "geoprior_20261208" / "results"
                  / "geoF_ctrlw4_det_s1__perimage_test_best.json")
    seed1_test = json.loads(seed1_file.read_text())
    record["stored_val_mae_m"] = val["mae_m"]
    record["seed_1_test_mae_m_archived"] = seed1_test["mae_m"]
    return record


def scene_scores(result, samples):
    groups = {}
    for index, error in zip(result["idx"], result["per_image_mae_m"], strict=True):
        groups.setdefault(samples[index][0], []).append(error)
    return {scene: {"n": len(errors), "mae_m": sum(errors) / len(errors)}
            for scene, errors in sorted(groups.items())}


def score_arm(name, frozen, dm, args, digest, device):
    directory = Path(os.environ["OUT_DIR"]) / name
    record = json.loads((directory / "train_done.json").read_text())
    weights = torch.load(directory / "last.pth", weights_only=True, map_location="cpu")
    run = weights["args"]
    if (run != record["args"] or run["reference_sha256"] != digest or run["reference_args"] != args
            or run["seed"] != 0 or run["max_steps"] is not None or name != run_name(run["arm"])
            or record["steps"] != 400 * run["epochs"] or record["skipped_batches"]):
        raise ValueError(f"{name} is not a complete T1 run for this reference")
    readout = make_readout(dm, args, run["arm"])
    readout.load_state_dict(weights["state_dict"], strict=True)
    model = DepthModel(frozen, readout.to(device)).eval()
    out = {"arm": run["arm"], "run": name, "checkpoint": "last.pth", "epochs": run["epochs"],
           "steps": record["steps"], "params": record["params"], "splits": {}}
    samples = {}
    for split in ("test", "val"):
        scored, samples[split], seconds = timed_score(model, dm, frozen.poses, args, split, device)
        scored["per_scene"] = scene_scores(scored, samples[split])
        scored["seconds"] = seconds
        out["splits"][split] = scored
        print(f"{name} {split} MAE {scored['mae_m']:.6f} m", flush=True)
    if run["arm"] in ("F", "Fphys"):
        model.shifted = True
        shifted, shifted_samples, seconds = timed_score(model, dm, frozen.poses, args, "test", device)
        verify_pair(out["splits"]["test"], shifted, samples["test"], shifted_samples)
        shifted["per_scene"] = scene_scores(shifted, shifted_samples)
        shifted["seconds"] = seconds
        shifted["shift_in_cells"] = {"elevation": 0.5, "azimuth": 0.5}
        shifted["alignment"] = "bilinear to original coarse centres; azimuth wraps, elevation clamps"
        shifted["interpretation"] = "descriptive"
        out["half_cell_test"] = shifted
    return out, samples


def verify_pair(a, b, samples_a, samples_b):
    if (samples_a != samples_b or a["idx"] != b["idx"]
            or a["target_sha256"] != b["target_sha256"]):
        raise RuntimeError(f"sample order, depth or masks differ on {a['split']}")


def paired_results(a, b, samples_a, samples_b):
    if a["steps"] != b["steps"] or max(a["params"], b["params"]) > min(a["params"], b["params"]) * 1.02:
        raise ValueError("T1 arms must have equal step counts and parameters within 2%")
    comparison = {}
    for split in ("test", "val"):
        x, y = a["splits"][split], b["splits"][split]
        verify_pair(x, y, samples_a[split], samples_b[split])
        pair = compare(x, y, samples=samples_a[split])
        pair.pop("go_bar")
        if split == "test":
            names = {"G": "R1", "Ftshuf": "R2", "Fbrand": "R3"}
            for f, other, sign in ((b, a, 1), (a, b, -1)):
                if f["arm"] in ("F", "Fphys") and other["arm"] in names:
                    gain = sign * pair["mean_diff_m"]
                    low = pair["ci95_m"][0] if sign == 1 else -pair["ci95_m"][1]
                    agrees = all(sign * s["mean_diff_m"] > 0 for s in pair["per_scene"].values())
                    pair["registered_reading"] = {
                        "name": names[other["arm"]], "gain_for_F_m": gain,
                        "gain_ci_low_m": low, "all_test_scenes_favour_F": agrees,
                        "met": gain > 0.014 and low > 0.010 and agrees,
                    }
        comparison[split] = pair
    va, vb = (run["splits"]["val"]["angular_scale"]["placement_11_to_90_deg_m"] for run in (a, b))
    comparison["val"]["placement_11_to_90_deg_diff_m"] = va - vb
    return comparison


def scoring_budget(frozen, dm, args, device):
    """Time the full scoring workload using freshly initialised read-outs; retain durations only."""
    durations = {}
    for arm in ("G", "F"):
        torch.manual_seed(0)
        model = DepthModel(frozen, make_readout(dm, args, arm).to(device)).eval()
        durations[arm] = {}
        for split in ("val", "test"):
            _, _, seconds = timed_score(model, dm, frozen.poses, args, split, device)
            durations[arm][split] = seconds
            print(f"{arm} scoring workload {split}: {seconds:.1f} s", flush=True)
        if arm == "F":
            model.shifted = True
            _, _, seconds = timed_score(model, dm, frozen.poses, args, "test", device)
            durations[arm]["half_cell_test"] = seconds
            print(f"{arm} half-cell scoring workload: {seconds:.1f} s", flush=True)
    return durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="*")
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--time-scoring", nargs=2, metavar=("G_TIMING_RUN", "F_TIMING_RUN"),
                        help="reserve time for final scoring and derive E from the two timing runs")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=os.environ.get("SCORE_DEVICE", "cuda"))
    opts = parser.parse_args()
    if opts.gate_only or opts.time_scoring:
        if opts.arms or (opts.gate_only and opts.time_scoring):
            parser.error("choose a pair, --gate-only, or --time-scoring")
    elif len(opts.arms) != 2 or len(set(opts.arms)) != 2 or any(arm not in ARMS for arm in opts.arms):
        parser.error("give two distinct arms from " + ", ".join(ARMS))
    if opts.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    frozen, dm, args, digest = load_reference(opts.device)
    gate = reference_gate(frozen, dm, args, digest, opts.device)
    write_report("reference_gate.json", gate)
    if opts.gate_only:
        return
    if opts.time_scoring:
        root = Path(os.environ["OUT_DIR"])
        timing = {}
        for arm, name in zip(("G", "F"), opts.time_scoring, strict=True):
            if Path(name).name != name or not name.startswith("timing_"):
                parser.error("timing run names must start with timing_")
            run = json.loads((root / name / "train_done.json").read_text())
            if (run["steps"] != 200 or run["steps_per_epoch"] != 400 or run["args"]["arm"] != arm
                    or run["args"]["reference_sha256"] != digest or run["args"]["device"] != opts.device):
                raise ValueError(f"{name} is not the expected 200-step timing run for {arm}")
            timing[arm] = {"run": name, "seconds": run["seconds"], "seconds_per_step": run["seconds_per_step"],
                           "steps": run["steps"], "params": run["params"]}
        scoring = scoring_budget(frozen, dm, args, opts.device)
        reserve = max(sum(parts.values()) for parts in scoring.values())
        epoch = 400 * max(run["seconds_per_step"] for run in timing.values())
        epochs = max(0, math.floor((0.9 * 3600 - reserve) / epoch))
        write_report("timing.json", {"training": timing, "scoring_seconds": scoring,
                                    "budget_gpu_hours": 0.9, "seconds_per_epoch": epoch,
                                    "scoring_reserve_seconds": reserve, "epochs": epochs,
                                    "total_seconds": epochs * epoch + reserve})
        return

    a, sa = score_arm(run_name(opts.arms[0]), frozen, dm, args, digest, opts.device)
    b, sb = score_arm(run_name(opts.arms[1]), frozen, dm, args, digest, opts.device)
    comparison = paired_results(a, b, sa, sb)
    report = {"runA": a, "runB": b, "device": opts.device, "reference_gate": gate,
              "split_policy": "off3", "difference": "runA minus runB (positive favours runB)",
              "bootstrap_draws": 10000, "bootstrap_seed": 0, "comparison": comparison}
    write_report(f"pair_{opts.arms[0]}__{opts.arms[1]}.json", report)


if __name__ == "__main__":
    main()
