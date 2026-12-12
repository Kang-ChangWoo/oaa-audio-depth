"""Fit and evaluate the preregistered Phase G CPU selector (scikit-learn required)."""

import argparse
import json
import os
from pathlib import Path
import sys
import warnings

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from heading_select import (
    BOOTSTRAP_SEED, OFFSETS_DEG, REPO, RESAMPLES, RESULTS, paired_intervals, raw_path,
    to_relative_offsets, write_result,
)
from phase_probe import D, W_SCALE, magnitude_lr, weighted_phase_nearest


POOL_SIZE = (64, 8)
CV_FOLDS = 5
C_GRID = np.logspace(-6, 2, 9).tolist()
SHUFFLE_SEED = 0
IDENTITY_FIELDS = ("idx", "scene", "front_step", "heading_slots")
RUNS = (Path("geoF_ctrlw4_det_s0"), Path("geoF_ctrlw4_det_s1"))


def load_scores(seed, split):
    path = raw_path(RUNS[seed], split)
    with np.load(path) as archive:
        raw = {key: archive[key] for key in (*IDENTITY_FIELDS, "pair_mae_m", "seed")}
    slots = tuple(D._OFFS["r8"])
    samples = list(zip(raw["scene"], raw["front_step"]))
    n = len(samples)
    if (int(raw["seed"]) != seed or tuple(raw["heading_slots"]) != slots
            or not np.array_equal(raw["idx"], np.arange(n))
            or samples != D._Base(split, "r8").samples
            or raw["pair_mae_m"].shape != (n, len(slots), len(slots))):
        raise ValueError(f"Matrix metadata does not match the {split} dataset for seed {seed}")
    costs = to_relative_offsets(raw["pair_mae_m"])
    if not np.isfinite(costs).all():
        raise ValueError(f"Non-finite candidate costs in {path.name}")
    return raw, costs


@torch.inference_mode()
def collect_features(raw):
    slots = raw["heading_slots"].tolist()
    one_hot = np.eye(len(slots), dtype=np.float32)
    audio_dim = 4 * np.prod(POOL_SIZE)  # L/R magnitude and real/imaginary weighted phase.
    features = np.empty((len(raw["idx"]), len(slots), audio_dim + len(slots)), dtype=np.float32)
    root = Path(D.ROOT)
    pooled = {}
    for i, (scene, front) in enumerate(zip(raw["scene"], raw["front_step"])):
        for start, step in enumerate(D._group_steps(front, slots)):
            key = (scene, step)
            if key not in pooled:
                wav = D._load_wave1(root / scene / "audio_wav" / f"audio_{step:03d}.wav")
                pooled[key] = np.concatenate((magnitude_lr(wav, POOL_SIZE),
                                              weighted_phase_nearest(wav, POOL_SIZE)))
            features[i, start, :audio_dim] = pooled[key]
            features[i, start, audio_dim:] = one_hot[start]
    if not np.isfinite(features).all():
        raise ValueError("Non-finite selector features")
    return features.reshape(-1, features.shape[-1])


def classifier(c=1.0):
    # Newton-CG fits multinomial logistic regression for three classes with L2 by default.
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, solver="newton-cg", tol=1e-4,
                                                               max_iter=200))


def fit_selectors(features, labels, raw):
    # Each location has four front steps. Every front step contributes all four starts.
    location = raw["front_step"] // len(raw["heading_slots"])
    _, image_groups = np.unique(np.column_stack((raw["scene"], location)), axis=0,
                                return_inverse=True)
    groups = np.repeat(image_groups, len(raw["heading_slots"]))
    n_groups = len(np.unique(image_groups))
    if n_groups >= CV_FOLDS:
        splitter = GroupKFold(n_splits=CV_FOLDS)
        folds = list(splitter.split(features, labels, groups))
        grouping = "scene and front_step // 4"
    else:
        splitter = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=0)
        folds = list(splitter.split(features, labels))
        grouping = None

    # GridSearchCV keeps the first candidate on a tie, so run strongest L2 first.
    search = GridSearchCV(classifier(), {"logisticregression__C": C_GRID}, cv=folds,
                          scoring="accuracy", n_jobs=1, error_score="raise", verbose=1)
    shuffled_labels = np.random.default_rng(SHUFFLE_SEED).permutation(labels)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        search.fit(features, labels)
        c = search.best_params_["logisticregression__C"]
        control = classifier(c).fit(features, shuffled_labels)
    cv_report = {
        "splitter": type(splitter).__name__,
        "grouping": grouping,
        "n_scene_locations": n_groups,
        "n_folds": CV_FOLDS,
        "test_fold_sizes_rows": [len(holdout) for _, holdout in folds],
        "metric": "mean held-out oracle-label accuracy",
        "tie_break": "smallest C (strongest L2)",
        "selected_c": c,
        "grid": [{"c": value, "mean_accuracy": float(score)}
                 for value, score in zip(C_GRID, search.cv_results_["mean_test_score"])],
    }
    return search.best_estimator_, control, cv_report


def policy_metrics(raw, costs, fixed_offsets, prediction):
    oracle_labels = costs.argmin(axis=-1)
    selector = np.take_along_axis(costs, prediction[..., None], axis=-1)[..., 0]
    best_fixed = costs[:, np.arange(len(fixed_offsets)), fixed_offsets]
    oracle = costs.min(axis=-1)
    mae = np.stack((selector, best_fixed, oracle), axis=-1)
    differences = np.stack((best_fixed - selector, selector - oracle), axis=-1)
    correct = prediction == oracle_labels

    def row(errors, paired, hits, ci=None):
        if ci is None:
            ci = paired_intervals(paired)
        return {
            "n_images": len(errors),
            "mean_mae_m": dict(zip(("selector", "best_fixed", "oracle"), errors.mean(0).tolist())),
            "best_fixed_minus_selector": {"mean_m": float(paired[:, 0].mean()),
                                          "ci95_m": ci[:, 0].tolist()},
            "selector_minus_oracle": {"mean_m": float(paired[:, 1].mean()),
                                      "ci95_m": ci[:, 1].tolist()},
            "oracle_label_accuracy": float(hits.mean()),
        }

    image_mae = mae.mean(axis=1)
    image_differences = differences.mean(axis=1)
    image_accuracy = correct.mean(axis=1)
    scenes = raw["scene"]
    by_scene = {}
    for scene in np.unique(scenes):
        mask = scenes == scene
        by_scene[str(scene)] = row(image_mae[mask], image_differences[mask], image_accuracy[mask])
    start_ci = paired_intervals(differences)
    return {
        "pooled": row(image_mae, image_differences, image_accuracy),
        "by_scene": by_scene,
        "by_start_slot": {
            str(slot): row(mae[:, i], differences[:, i], correct[:, i], start_ci[:, i])
            for i, slot in enumerate(raw["heading_slots"])
        },
    }


def check_aligned(reference, other):
    if any(not np.array_equal(reference[key], other[key]) for key in IDENTITY_FIELDS):
        raise ValueError("Seed matrices disagree on image or heading order")


def evaluate():
    val, val_costs = load_scores(0, "val")
    val_labels = val_costs.argmin(axis=-1).ravel()
    print(f"Fitting on {len(val_labels)} VAL rows from seed 0", flush=True)
    model, control, cv = fit_selectors(collect_features(val), val_labels, val)

    test, test_costs = load_scores(0, "test")
    if np.intersect1d(val["scene"], test["scene"]).size:
        raise ValueError("VAL and TEST scenes must be disjoint")
    print(f"Evaluating both seeds on {len(test['idx'])} TEST images", flush=True)
    test_features = collect_features(test)
    prediction = model.predict(test_features).reshape(test_costs.shape[:2])
    shuffled_prediction = control.predict(test_features).reshape(prediction.shape)

    val_other, val_costs_other = load_scores(1, "val")
    test_other, test_costs_other = load_scores(1, "test")
    check_aligned(val, val_other)
    check_aligned(test, test_other)

    by_seed = {}
    for seed, costs in enumerate((test_costs, test_costs_other)):
        val_seed_costs = (val_costs, val_costs_other)[seed]
        fixed = val_seed_costs.mean(axis=0).argmin(axis=-1)
        result = policy_metrics(test, costs, fixed, prediction)
        pooled_gain = result["pooled"]["best_fixed_minus_selector"]
        result["pass_checks"] = {
            "pooled_gain_positive": pooled_gain["mean_m"] > 0,
            "pooled_ci_lower_positive": pooled_gain["ci95_m"][0] > 0,
            "all_three_scene_gains_positive": len(result["by_scene"]) == 3 and all(
                scene["best_fixed_minus_selector"]["mean_m"] > 0
                for scene in result["by_scene"].values()),
        }
        result["val_best_fixed_offset_deg_by_start_slot"] = {
            str(slot): OFFSETS_DEG[offset] for slot, offset in zip(val["heading_slots"], fixed)
        }
        result["shuffled_val_labels"] = policy_metrics(test, costs, fixed, shuffled_prediction)
        by_seed[str(seed)] = result

    passed = all(all(result["pass_checks"].values()) for result in by_seed.values())
    return {
        "win": int(passed),
        "pass": passed,
        "pass_rule": "Positive pooled best-fixed minus selector MAE with a 95% paired "
                     "image-bootstrap CI entirely above zero and positive gains in all three "
                     "test scenes, for both seeds.",
        "data_module": "data_0422",
        "matrix_paths": {str(seed): {split: str(raw_path(run, split).relative_to(REPO))
                                      for split in ("val", "test")}
                         for seed, run in enumerate(RUNS)},
        "val_label_seed": 0,
        "n_val_images": len(val["idx"]),
        "n_val_rows": len(val_labels),
        "n_features": test_features.shape[1],
        "features": {"magnitude": "two log1p STFT magnitudes", "phase": "wcohn real and imaginary",
                     "phase_scale": W_SCALE, "pool_frequency_time": list(POOL_SIZE),
                     "start_slot_one_hot": True},
        "fit": {"model": "standardised multinomial logistic regression with L2 (Newton-CG)",
                "scikit_learn_version": sklearn.__version__, "cv": cv},
        "shuffled_control": {"seed": SHUFFLE_SEED, "scope": "all VAL label rows",
                             "c": cv["selected_c"]},
        "offset_tie_break_deg": list(OFFSETS_DEG),
        "best_fixed": "Choose an offset per start slot on each seed's VAL matrix.",
        "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED, "unit": "image",
                      "method": "percentile", "confidence": 0.95,
                      "pooling": "Equal weight per start within each image."},
        "by_seed": by_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "heading_selector_test.json")
    args = parser.parse_args()
    if os.environ.get("DATA_MODULE") != "data_0422":
        parser.error("set DATA_MODULE=data_0422")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1), threadpool_limits(limits=2, user_api="blas"):
        result = evaluate()
    write_result(args.output, "w", lambda f: f.write(json.dumps(result, indent=2, allow_nan=False) + "\n"))
    print(f"Phase G selector {'PASS' if result['pass'] else 'FAIL'}. Saved {args.output.name}.")


if __name__ == "__main__":
    main()
