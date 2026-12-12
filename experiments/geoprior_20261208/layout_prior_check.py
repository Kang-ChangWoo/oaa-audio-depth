"""Evaluate depth-only priors conditioned on ground-truth Replica layout."""

import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.data import get_data_module
from core.metrics import cos_lat


HEIGHT, WIDTH = 64, 128
SECTORS = 8
SECTOR_WIDTH = WIDTH // SECTORS
PCA_COMPONENTS = 64
RIDGE_ALPHA = 10.0
K = 8
OUTPUT = Path(__file__).with_name("results") / "layout_prior_check_val.json"


@torch.inference_mode()
def load_maps(dataset):
    depths = np.empty((len(dataset), HEIGHT, WIDTH), dtype=np.float32)
    masks = np.empty_like(depths)
    for i, sample in enumerate(dataset.samples):
        depth, mask = dataset._depth(*sample)
        pooled_depth, coverage = F.interpolate(
            torch.stack((depth * mask, mask)), size=(HEIGHT, WIDTH), mode="area"
        )[:, 0].numpy()
        depths[i] = np.divide(
            pooled_depth, coverage, out=np.zeros_like(pooled_depth), where=coverage > 0
        )
        masks[i] = coverage
        if (i + 1) % 1200 == 0:
            print(f"Loaded {dataset.split} depth maps {i + 1}/{len(dataset)}", file=sys.stderr)
    return depths, masks


def column_sums(depths, weights):
    """Keep upper and lower weighted sums per column so yaw shifts are cheap."""
    shape = (-1, 2, HEIGHT // 2, WIDTH)
    return (
        (depths * weights).reshape(shape).sum(axis=2),
        weights.reshape(shape).sum(axis=2),
    )


def descriptor(columns, shift=0):
    depth, weight = (
        np.roll(sums, shift, axis=-1).reshape(-1, 2, SECTORS, SECTOR_WIDTH).sum(axis=-1)
        for sums in columns
    )
    full_depth, full_weight = depth.sum(axis=1), weight.sum(axis=1)
    total_weight = full_weight.sum(axis=1, keepdims=True)
    if np.any(total_weight <= 0):
        raise ValueError("A depth map has no valid pixels")
    mean = full_depth.sum(axis=1, keepdims=True) / total_weight
    full = np.divide(
        full_depth, full_weight, out=np.broadcast_to(mean, full_depth.shape).copy(),
        where=full_weight > 0,
    )
    halves = np.divide(
        depth, weight, out=np.broadcast_to(full[:, None, :], depth.shape).copy(),
        where=weight > 0,
    )
    return np.column_stack((full, halves.reshape(-1, 2 * SECTORS))), mean


def mean_map(depths, masks):
    depth_sum = (depths * masks).sum(axis=0, dtype=np.float64)
    count = masks.sum(axis=0, dtype=np.float64)
    fallback = depth_sum.sum() / count.sum()
    return np.divide(
        depth_sum, count, out=np.full_like(depth_sum, fallback), where=count > 0
    ).astype(np.float32)


def ridge_prediction(train_depths, train_masks, template, train_desc, val_desc):
    # Fill fully missing train cells with the TRAIN mean at that pixel before PCA.
    centered = np.where(train_masks > 0, train_depths - template, 0).reshape(len(train_depths), -1)
    mean_residual = centered.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered -= mean_residual
    pca_mean = template.ravel() + mean_residual

    # Randomized PCA with oversampling and power iterations, using only training maps.
    rng = np.random.default_rng(0)
    sketch = rng.standard_normal((centered.shape[1], PCA_COMPONENTS + 16), dtype=np.float32)
    basis = np.linalg.qr(centered @ sketch, mode="reduced")[0]
    for _ in range(3):
        right = np.linalg.qr(centered.T @ basis, mode="reduced")[0]
        basis = np.linalg.qr(centered @ right, mode="reduced")[0]
    components = np.linalg.svd(basis.T @ centered, full_matrices=False)[2][:PCA_COMPONENTS]
    scores = centered @ components.T

    feature_mean = train_desc.mean(axis=0, dtype=np.float64)
    feature_scale = train_desc.std(axis=0, dtype=np.float64)
    feature_scale[feature_scale == 0] = 1
    x = (train_desc - feature_mean) / feature_scale
    gram = x.T @ x + RIDGE_ALPHA * np.eye(x.shape[1])
    coefficients = np.linalg.solve(gram, x.T @ scores)
    val_x = (val_desc - feature_mean) / feature_scale
    predicted_scores = val_x @ coefficients + scores.mean(axis=0)
    return (predicted_scores.astype(np.float32) @ components + pca_mean).reshape(-1, HEIGHT, WIDTH)


def neighbour_maps(train_depths, train_masks, template, neighbours, shifts=None):
    predictions = np.empty((len(neighbours), HEIGHT, WIDTH), dtype=np.float32)
    for start in range(0, len(neighbours), 64):
        batch = slice(start, start + 64)
        indices = neighbours[batch]
        depths, masks = train_depths[indices], train_masks[indices]
        if shifts is not None:
            yaw = np.take_along_axis(shifts[batch], indices, axis=1)
            cols = (np.arange(WIDTH) - yaw[:, :, None, None]) % WIDTH
            depths = np.take_along_axis(depths, cols, axis=-1)
            masks = np.take_along_axis(masks, cols, axis=-1)
        coverage = masks.sum(axis=1)
        predictions[batch] = np.divide(
            (depths * masks).sum(axis=1), coverage,
            out=np.broadcast_to(template, coverage.shape).copy(), where=coverage > 0,
        )
    return predictions


def knn_predictions(train_depths, train_masks, template, train_columns, train_desc, val_desc):
    val_norm = (val_desc ** 2).sum(axis=1, keepdims=True)

    def squared_distance(desc):
        distances = val_desc @ desc.T
        distances *= -2
        distances += val_norm
        distances += (desc ** 2).sum(axis=1)
        return distances

    best_distances = squared_distance(train_desc)
    neighbours = np.argpartition(best_distances, K - 1, axis=1)[:, :K].copy()
    unaligned = neighbour_maps(train_depths, train_masks, template, neighbours)
    best_shifts = np.zeros(best_distances.shape, dtype=np.uint8)
    for shift in range(1, WIDTH):
        shifted_desc, _ = descriptor(train_columns, shift)
        distances = squared_distance(shifted_desc)
        best_shifts[distances < best_distances] = shift
        np.minimum(best_distances, distances, out=best_distances)
    aligned = neighbour_maps(train_depths, train_masks, template, neighbours, best_shifts)
    # Re-select under the optimized distance as a separate retrieval variant.
    aligned_neighbours = np.argpartition(best_distances, K - 1, axis=1)[:, :K].copy()
    aligned_retrieval = neighbour_maps(train_depths, train_masks, template, aligned_neighbours, best_shifts)
    return unaligned, aligned, aligned_retrieval


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit('Run with CUDA_VISIBLE_DEVICES="".')
    if os.environ.get("DATA_MODULE") != "data_0422" or os.environ.get("R0422_SPLIT", "off3") != "off3":
        raise SystemExit("Source env.local.sh and set DATA_MODULE=data_0422 for the off3 split.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = get_data_module()
    train, val = data._Base("train", "r8"), data._Base("val", "r8")
    train_scenes = {scene for scene, _ in train.samples}
    val_scenes = np.array([scene for scene, _ in val.samples])
    if len(train) != 4800 or len(val) != 1200 or train_scenes.intersection(val_scenes):
        raise ValueError("Expected the complete scene-disjoint Replica off3 train and val splits")

    train_depths, train_masks = load_maps(train)
    val_depths, val_masks = load_maps(val)
    latitude = cos_lat(HEIGHT, "cpu").numpy()[None, :, None]
    val_weights = val_masks * latitude
    train_columns = column_sums(train_depths, train_masks * latitude)
    train_desc, _ = descriptor(train_columns)
    val_desc, val_mean = descriptor(column_sums(val_depths, val_weights))
    template = mean_map(train_depths, train_masks)
    val_area = val_weights.sum(axis=(1, 2), dtype=np.float64)
    mae_m, by_scene = {}, {scene: {} for scene in sorted(set(val_scenes))}

    def score(name, pred):
        image_mae = (np.abs(pred - val_depths) * val_weights).sum(axis=(1, 2), dtype=np.float64)
        image_mae *= data.MAX_DEPTH / val_area
        mae_m[name] = round(float(image_mae.mean()), 6)
        for scene, results in by_scene.items():
            results[name] = round(float(image_mae[val_scenes == scene].mean()), 6)

    half_means = val_desc[:, SECTORS:].reshape(-1, 2, SECTORS)
    piecewise = half_means[:, np.arange(HEIGHT)[:, None] // (HEIGHT // 2),
                           np.arange(WIDTH) // SECTOR_WIDTH]
    score("a_piecewise", piecewise)
    template_mean = (template * val_weights).sum(axis=(1, 2), dtype=np.float64) / val_area
    score("b_train_mean_offset", template + (val_mean[:, 0] - template_mean)[:, None, None])
    print("Fitting PCA and ridge on train", file=sys.stderr)
    score("c_pca_ridge", ridge_prediction(train_depths, train_masks, template, train_desc, val_desc))
    print("Searching unaligned and yaw-aligned neighbours", file=sys.stderr)
    unaligned, aligned, aligned_retrieval = knn_predictions(
        train_depths, train_masks, template, train_columns, train_desc, val_desc
    )
    score("d_knn", unaligned)
    score("d_knn_aligned", aligned)
    score("d_knn_aligned_retrieval", aligned_retrieval)

    result = {
        "dataset": "data_0422/off3/r8",
        "n_train": len(train),
        "n_val": len(val),
        "resolution_hw": [HEIGHT, WIDTH],
        "metric": "per-image cos-latitude x fractional-mask weighted MAE in metres, averaged over images",
        "descriptor": "GT means for eight azimuth bins [-180, -135, ..., 180] and each bin's upper and lower halves; 0 deg at column centre",
        "ridge": {"pca_components": PCA_COMPONENTS, "pca_seed": 0, "alpha": RIDGE_ALPHA},
        "knn": {
            "k": K,
            "distance": "Euclidean on raw descriptor values",
            "aligned_yaw_shifts": WIDTH,
            "aligned": "shift the same eight neighbours",
            "aligned_retrieval": "select eight neighbours by their best-shift distance",
        },
        "mae_m": mae_m,
        "mae_m_by_scene": by_scene,
        "full_pair_reference": {
            "run": "geoF_ctrlw4_det_s0",
            "val_mae_m": 0.265,
            "resolution_hw": [data.H, data.W],
            "source": "experiments/geoprior_20261208/README.md",
        },
        "e_model_prediction_descriptor": "skipped (GPU inference outside CPU-only scope)",
    }
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=OUTPUT.parent, delete=False) as temp:
        pending = Path(temp.name)
        temp.write(payload)
    try:
        if pending.read_text() != payload:
            raise OSError("Result write verification failed")
        pending.chmod(0o644)
        pending.replace(OUTPUT)
    finally:
        pending.unlink(missing_ok=True)
    print(payload, end="")


if __name__ == "__main__":
    main()
