"""Replica X1: train-only Ambisonic convention search and frozen validation."""

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import next_fast_len
from scipy.signal import hilbert
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import data_0422 as data
from core.metrics import cos_lat

if __package__:
    from .sh import beam_matrix, verify
else:
    from sh import beam_matrix, verify


GRID = (16, 32)
WINDOW = 2799
METRES_PER_SAMPLE = 343.0 / (2 * data.SR)
TRAIN_SCENES = ("apartment_0", "frl_apartment_0", "office_0", "room_0")
TRAIN_STEPS = (4 * np.linspace(0, 99, 20, dtype=int)[:, None] + np.arange(4)).ravel()
NORMALIZATIONS = ("N3D", "SN3D")
FRAMES = ("world_fixed", "agent_turning")
THRESHOLDS = (0.025, 0.05, 0.1, 0.2, 0.35, 0.5)
ESTIMATORS = tuple(f"first_arrival_{threshold:g}" for threshold in THRESHOLDS) + ("energy_centroid",)
WORKERS = 6
BOOTSTRAPS = 2000
HABITAT_FROM_ERP = np.diag([1, 1, -1])
FFT_LENGTH = next_fast_len(WINDOW + 64)
SEARCH_JSON = HERE / "results" / "x1_convention_search.json"
VAL_JSON = HERE / "results" / "x1_val.json"
CONVENTION_JSON = HERE / "convention.json"
ERP_METADATA = {
    "ray_source": "model/oaa.py:_dir_pe",
    "pose_sign_source": "train_oaa.py (yaw_flip) and AMBI_ROOT locations.json",
    "coordinates": "x right, y up, z forward (left-handed view coordinates)",
    "forward": "azimuth zero at the center boundary, between columns 15 and 16 on the coarse grid",
    "latitude_order": "south to north",
    "azimuth_order": "negative pi to positive pi, pixel centers",
    "ray_xyz": ["cos(el)*sin(az)", "sin(el)", "cos(el)*cos(az)"],
    "habitat_from_erp": HABITAT_FROM_ERP.tolist(),
}


def erp_rays(height, width):
    """Match model/oaa.py:_dir_pe's center-sampled rays, in float64."""
    el = np.pi * ((np.arange(height) + 0.5) / height - 0.5)
    az = 2 * np.pi * ((np.arange(width) + 0.5) / width - 0.5)
    el, az = np.meshgrid(el, az, indexing="ij")
    return np.stack((np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)), axis=-1)


RAYS = erp_rays(*GRID).reshape(-1, 3)
Z_FACTOR = np.abs(RAYS).max(axis=-1)
NATIVE_Z_FACTOR = torch.from_numpy(np.abs(erp_rays(data.H, data.W)).max(axis=-1).astype(np.float32))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_cache(cache_root, scene, kind):
    return np.load(cache_root / f"{scene}_{kind}.npy", mmap_mode="r", allow_pickle=False)


def step_rotations(ambi_root, scene):
    """Return ERP-local-to-zero-yaw rotation matrices from Habitat wxyz quaternions."""
    records = json.loads((ambi_root / scene / "locations.json").read_text())
    if [record["step_idx"] for record in records] != list(range(400)):
        raise ValueError(f"{scene}: unexpected locations.json step indices")
    positions = np.array([record["position"] for record in records]).reshape(-1, 4, 3)
    np.testing.assert_allclose(positions, np.broadcast_to(positions[:, :1], positions.shape))
    quats = np.array([record["rotation"] for record in records])
    matrices = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()
    matrices = HABITAT_FROM_ERP @ matrices @ HABITAT_FROM_ERP
    yaw_slots = yaw_matrix(-90 * np.arange(4))
    np.testing.assert_allclose(matrices, np.tile(yaw_slots, (100, 1, 1)), atol=1e-7, rtol=0)
    return matrices


def yaw_matrix(degrees):
    yaw_vectors = np.asarray(degrees)[..., None] * np.array([0, 1, 0])
    return Rotation.from_rotvec(yaw_vectors, degrees=True).as_matrix()


def signed_axes():
    return np.array([np.diag(signs) @ np.eye(3, dtype=int)[list(perm)]
                     for perm in itertools.permutations(range(3))
                     for signs in itertools.product((1, -1), repeat=3)])


def directions_in_sh(rays, axis, frame, rotation):
    """Row-vector equivalent of axis.T @ rotation @ ray for a fixed-world SH frame."""
    return rays @ (rotation.T @ axis if frame == "world_fixed" else axis)


def grid_maps(axes, rotations):
    """Reuse beam estimates for candidates whose SH direction sets differ by grid reindexing."""
    bases = []
    lookups = []
    maps = []
    for frame, axis, rotation in itertools.product(FRAMES, axes, rotations):
        transformed = directions_in_sh(RAYS, axis, frame, rotation)
        keys = [tuple(direction) for direction in transformed.round(10)]
        for base, lookup in enumerate(lookups):
            if keys[0] in lookup:
                break
        else:
            base = len(bases)
            bases.append(transformed)
            lookup = {key: idx for idx, key in enumerate(keys)}
            lookups.append(lookup)
        permutation = np.array([lookup[key] for key in keys])
        np.testing.assert_allclose(bases[base][permutation], transformed, rtol=0, atol=1e-10)
        maps.append(base * len(RAYS) + permutation)
    maps = np.array(maps).reshape(len(FRAMES) * len(axes), 4 * len(RAYS))
    if len(np.unique(maps, axis=0)) != len(maps):
        raise ValueError("The steering mappings no longer define singleton symmetry classes")
    return np.concatenate(bases), maps.reshape(len(FRAMES), len(axes), 4, len(RAYS))


def echo_envelope(weights, response):
    """Hilbert magnitude after suppressing the known omnidirectional sample-zero impulse."""
    beams = weights @ response[:weights.shape[-1], :WINDOW]
    beams[:, 0] = 0.0
    return np.abs(hilbert(beams, N=FFT_LENGTH, axis=-1)[:, 1:WINDOW])


def sample_estimates(envelope, methods):
    peaks = envelope.max(axis=-1)
    estimates = {}
    for estimator in methods:
        if estimator == "energy_centroid":
            energy = np.square(envelope)
            samples = np.arange(1, WINDOW, dtype=np.float32)
            total = energy.sum(axis=-1)
            estimates[estimator] = np.divide(energy @ samples, total,
                                             out=np.zeros_like(total), where=total > 0)
        else:
            threshold = float(estimator.removeprefix("first_arrival_"))
            first = (envelope > (threshold * peaks)[:, None]).argmax(axis=-1) + 1
            estimates[estimator] = np.where(peaks > 0, first, 0)
    return np.stack([estimates[method] for method in methods])


def coarse_depth(depth):
    """Nearest fine pixels to beam centers, resolving ties toward larger indices."""
    stride_h, stride_w = data.H // GRID[0], data.W // GRID[1]
    return depth[..., stride_h // 2::stride_h, stride_w // 2::stride_w]


def unit_ranks(array):
    ranks = rankdata(array, axis=-1)
    centered = ranks - ranks.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(centered, axis=-1, keepdims=True)
    return np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 0)


def rank_correlation(pred, truth, valid):
    """Spearman over valid directions with average ties; constant ranks score zero."""
    if np.count_nonzero(valid) < 2:
        return np.zeros(pred.shape[:-1], dtype=np.float64)
    return unit_ranks(pred[..., valid]) @ unit_ranks(truth[valid])


def score_training_image(response, depth, weights, mapping):
    target = coarse_depth(depth).ravel()
    valid = target > 0
    truth_range = (target * data.MAX_DEPTH) / Z_FACTOR
    scores = []
    for matrix in weights:
        estimates = sample_estimates(echo_envelope(matrix, response), ESTIMATORS)
        if valid.all():
            # A direction permutation also permutes its ranks when the mask is full.
            grids = estimates.reshape(len(ESTIMATORS), -1, len(RAYS))
            scores.append(unit_ranks(grids).reshape(estimates.shape)[:, mapping] @ unit_ranks(truth_range))
        else:
            scores.append(rank_correlation(estimates[:, mapping], truth_range, valid))
    return np.array(scores).transpose(0, 2, 3, 1)


def checked_training_scores(ambi_root, cache_root, axes):
    rotations = {scene: step_rotations(ambi_root, scene) for scene in TRAIN_SCENES}
    base_rays, mappings = grid_maps(axes, rotations[TRAIN_SCENES[0]][:4])
    weights = [beam_matrix(base_rays, normalization=norm).astype(np.float32)
               for norm in NORMALIZATIONS]
    print(f"Scoring {len(TRAIN_SCENES)} train scenes x {len(TRAIN_STEPS)} steps", flush=True)

    groups = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for scene in TRAIN_SCENES:
            audio = load_cache(cache_root, scene, "ambi5")
            depth = load_cache(cache_root, scene, "depth")
            jobs = [
                pool.submit(score_training_image, audio[step], depth[step], weights,
                            mappings[:, :, step % 4])
                for step in TRAIN_STEPS
            ]
            groups.extend(job.result() for job in jobs)
            print(f"Convention search scored {scene}", flush=True)
    return np.stack(groups).reshape(len(groups), -1, len(ESTIMATORS))


def candidate_records(axes):
    return [
        {"normalization": norm, "frame": frame, "axis_sh_to_zero_yaw_erp": axis.tolist()}
        for norm, frame, axis in itertools.product(NORMALIZATIONS, FRAMES, axes)
    ]


def score_interval(best, others, controls):
    """Paired bootstrap of locations, keeping the four yaws together within each train scene."""
    n_scenes, n_locations, n_yaws = len(TRAIN_SCENES), len(TRAIN_STEPS) // 4, 4
    rng = np.random.default_rng(0)
    counts = rng.multinomial(n_locations, np.full(n_locations, 1 / n_locations),
                             size=(BOOTSTRAPS, n_scenes)).reshape(BOOTSTRAPS, -1)
    counts = counts / (n_locations * n_scenes)

    def location_means(array):
        return array.reshape(n_scenes * n_locations, n_yaws, -1).mean(axis=1)

    best_means = (counts @ location_means(best)).ravel()
    maxima = (counts @ location_means(others)).max(axis=1)
    control_means = counts @ location_means(controls)
    return {
        "margin_vs_best_outside_class_ci95": np.quantile(best_means - maxima, [0.025, 0.975]).tolist(),
        "margin_vs_wrong_yaw_ci95": np.quantile(best_means[:, None] - control_means,
                                               [0.025, 0.975], axis=0).T.tolist(),
    }


def search(ambi_root, cache_root):
    if not set(TRAIN_SCENES) <= set(data._scenes("train")):
        raise ValueError("X1 search scenes must belong to off3 train")
    axes = signed_axes()
    scores = checked_training_scores(ambi_root, cache_root, axes)
    means = scores.mean(axis=0)
    best_method = means.argmax(axis=1)
    records = candidate_records(axes)
    ranking = np.argsort(-means.max(axis=1), kind="stable")
    best, runner_up = ranking[:2]
    estimator = best_method[best]
    winner_scores = scores[:, best, estimator]
    winner_mean = means[best, estimator]
    runner_mean = means[runner_up, best_method[runner_up]]

    # A wrong local yaw composes with the axis mapping as Y(-yaw) @ axis.
    # The metadata rotations are all around the same vertical axis and commute with this control.
    # These rows are identical to explicitly re-steering the winning beams before measuring ToF.
    matrix = np.array(records[best]["axis_sh_to_zero_yaw_erp"])
    wrong_yaws = (90, 180, 270)
    controls = []
    control_indices = []
    for yaw in wrong_yaws:
        wrong_axis = np.rint(yaw_matrix(-yaw)).astype(int) @ matrix
        wrong_mapping = {**records[best], "axis_sh_to_zero_yaw_erp": wrong_axis.tolist()}
        wrong_index = records.index(wrong_mapping)
        control_indices.append(wrong_index)
        controls.append({"yaw_deg": yaw, "candidate_index": wrong_index,
                         "mean_image_spearman": float(means[wrong_index, estimator])})
    control_scores = scores[:, control_indices, estimator]

    # The searched candidates have distinct steering mappings on the four-yaw grid.
    # Rotating the image without rotating GT is a different class, as are distinct SH order gains.
    other_scores = np.delete(scores, best, axis=1).reshape(len(scores), -1)
    intervals = score_interval(winner_scores, other_scores, control_scores)
    separated = (intervals["margin_vs_best_outside_class_ci95"][0] > 0
                 and all(ci[0] > 0 for ci in intervals["margin_vs_wrong_yaw_ci95"])
                 and all(control["mean_image_spearman"] <= runner_mean + 1e-12 for control in controls))
    output = {
        "status": "convention_found" if separated else "convention_not_found",
        "win": 1 if separated else 0,
        "train_scenes": TRAIN_SCENES,
        "steps_per_scene": TRAIN_STEPS.tolist(),
        "n_images": len(scores),
        "erp": ERP_METADATA,
        "grid_hw": GRID,
        "ground_truth": "nearest fine-grid center z-depth divided by max absolute ray component",
        "audio": {
            "sample_rate_hz": data.SR, "window_samples": WINDOW, "speed_of_sound_m_s": 343,
            "envelope": "Hilbert magnitude, zero-padded on the right, scored from sample 1",
            "fft_length": FFT_LENGTH, "removed_direct_sample": 0,
        },
        "sh_verification": verify(),
        "undefined_spearman": "constant ranks or fewer than two valid directions score zero",
        "ranking_definition": "best train estimator per convention, ordered by mean per-image Spearman",
        "symmetry_class_definition": "identical steering and per-order gains across all rays and poses; singleton classes",
        "clear_margin_rule": "positive paired 95% location-bootstrap lower bound vs best outside class "
                             "and each wrong yaw, and every wrong-yaw mean at or below best outside-class mean",
        "bootstrap_draws": BOOTSTRAPS,
        "best_candidate_index": int(best),
        "best_outside_class_index": int(runner_up),
        "margin_vs_best_outside_class": float(winner_mean - runner_mean),
        "wrong_yaw_estimator": ESTIMATORS[estimator],
        "wrong_yaw_control": controls,
        **intervals,
        "best_mean_spearman_by_frame": {
            frame: float(max(means[i].max() for i, record in enumerate(records) if record["frame"] == frame))
            for frame in FRAMES
        },
        "ranking": [
            {
                **records[i],
                "candidate_index": int(i),
                "best_estimator": ESTIMATORS[best_method[i]],
                "mean_image_spearman": float(means[i, best_method[i]]),
                "mean_image_spearman_by_estimator": dict(zip(ESTIMATORS, means[i].tolist(), strict=True)),
                "mean_image_spearman_by_scene": dict(zip(
                    TRAIN_SCENES, scores[:, i, best_method[i]].reshape(len(TRAIN_SCENES), -1).mean(axis=1).tolist(),
                    strict=True)),
            }
            for i in ranking
        ],
    }
    if separated:
        convention = {
            **records[best],
            "channel_order": "ACN",
            "basis": "sh.py:beam_matrix, real without Condon–Shortley phase, Y00=1",
            "axis_definition": "axis_sh_to_zero_yaw_erp maps SH column vectors to the zero-yaw ERP frame. "
                               "For world_fixed, axis_sh_to_front_erp = (H @ Q @ H).T @ axis_sh_to_zero_yaw_erp; "
                               "for agent_turning it equals axis_sh_to_zero_yaw_erp. H is habitat_from_erp and Q is "
                               "the front step's Habitat local-to-world rotation (wxyz in locations.json). "
                               "Apply axis_sh_to_front_erp.T to each front ERP ray before evaluating the basis.",
            "erp": ERP_METADATA,
            "x1_estimator": ESTIMATORS[estimator],
            "x1_search": "results/x1_convention_search.json",
        }
        write_json(CONVENTION_JSON, convention)
    write_json(SEARCH_JSON, output)
    saved = json.loads(SEARCH_JSON.read_text())
    print(json.dumps({key: saved[key] for key in (
        "status", "margin_vs_best_outside_class", "margin_vs_best_outside_class_ci95", "wrong_yaw_control",
        "best_mean_spearman_by_frame")}, indent=2), flush=True)
    print(json.dumps(saved["ranking"][:2], indent=2), flush=True)
    return separated


def mean_train_depth(cache_root):
    sums = np.zeros((data.H, data.W), dtype=np.float64)
    counts = np.zeros((data.H, data.W), dtype=np.int32)
    count = 0
    for scene in data._scenes("train"):
        depth = load_cache(cache_root, scene, "depth")
        for start in range(0, len(depth), 32):
            batch = depth[start:start + 32]
            sums += batch.sum(axis=0, dtype=np.float64)
            counts += (batch > 0).sum(axis=0, dtype=np.int32)
        count += len(depth)
    if count != 4800:
        raise ValueError(f"Expected 4800 train images for the mean map, got {count}")
    return (sums / counts.clip(min=1) * data.MAX_DEPTH).astype(np.float32)


def predict_image(response, weights, estimator):
    return np.stack([
        sample_estimates(echo_envelope(matrix, response), (estimator,))[0] * METRES_PER_SAMPLE
        for matrix in weights
    ]).astype(np.float32)


def save_examples(examples, cache_root):
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), 3, figsize=(11, 7), layout="constrained")
    for row, (scene, step, gt, order5, order1) in enumerate(examples):
        for col, image in enumerate((gt, order5, order1)):
            ax = axes[row, col]
            plot = ax.imshow(np.ma.masked_invalid(image), cmap="viridis", vmin=0, vmax=10)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(f"{scene}\nstep {step:03d}")
    for ax, title in zip(axes[0], ("GT z-depth", "Order 5", "Order 1"), strict=True):
        ax.set_title(title)
    fig.colorbar(plot, ax=axes, label="z-depth (m)", shrink=0.8)
    fig.savefig(cache_root / "x1_examples.png", dpi=140)
    plt.close(fig)


@torch.inference_mode()
def validate(ambi_root, cache_root):
    if not SEARCH_JSON.exists() or json.loads(SEARCH_JSON.read_text())["status"] != "convention_found":
        print("X1 validation skipped because the training convention did not separate.", flush=True)
        return
    convention = json.loads(CONVENTION_JSON.read_text())
    mean_map = mean_train_depth(cache_root)
    mean_coarse_range = coarse_depth(mean_map).ravel() / Z_FACTOR
    lattice_weights = cos_lat(data.H, "cpu")[:, None]
    axis = np.asarray(convention["axis_sh_to_zero_yaw_erp"])
    estimator = convention["x1_estimator"]
    examples_wanted = {0, 399, 600, 1000}
    examples = []
    rows = [f"order_{order}" for order in range(1, 6)] + ["train_mean_map"]
    results = {row: {"spearman": [], "mae_m": []} for row in rows}
    samples = data._index("val")
    if len(samples) != 1200:
        raise ValueError(f"Expected 1200 off3 validation samples, got {len(samples)}")

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        sample_index = 0
        for scene in data._scenes("val"):
            audio = load_cache(cache_root, scene, "ambi5")
            depth = load_cache(cache_root, scene, "depth")
            rotations = step_rotations(ambi_root, scene)
            per_slot = []
            for rotation in rotations[:4]:
                rays = directions_in_sh(RAYS, axis, convention["frame"], rotation)
                full = beam_matrix(rays, normalization=convention["normalization"]).astype(np.float32)
                per_slot.append([np.ascontiguousarray(full[:, :(order + 1) ** 2])
                                 for order in range(1, 6)])
            steps = [step for name, step in samples if name == scene]
            for start in range(0, len(steps), 16):
                group = steps[start:start + 16]
                jobs = [pool.submit(predict_image, audio[step], per_slot[step % 4], estimator)
                        for step in group]
                for step, job in zip(group, jobs, strict=True):
                    predicted = job.result()
                    z = np.array(depth[step]) * data.MAX_DEPTH
                    coarse = coarse_depth(z).ravel()
                    correlations = rank_correlation(
                        np.vstack((predicted, mean_coarse_range)), coarse / Z_FACTOR, coarse > 0
                    )
                    full_ranges = F.interpolate(torch.from_numpy(predicted.reshape(5, 1, *GRID)),
                                                size=(data.H, data.W), mode="bilinear",
                                                align_corners=False)[:, 0]
                    estimate_z = full_ranges * NATIVE_Z_FACTOR
                    gt = torch.from_numpy(z)
                    weight = (gt > 0) * lattice_weights
                    all_z = torch.cat((estimate_z, torch.from_numpy(mean_map)[None]))
                    errors = ((all_z - gt).abs() * weight).sum(dim=(-1, -2)) / weight.sum().clamp_min(1e-6)
                    for row, correlation, error in zip(rows, correlations, errors, strict=True):
                        results[row]["spearman"].append(float(correlation))
                        results[row]["mae_m"].append(float(error))
                    if sample_index in examples_wanted:
                        examples.append((scene, step, np.where(z > 0, z, np.nan),
                                         estimate_z[4].numpy(), estimate_z[0].numpy()))
                    sample_index += 1
            print(f"Validation scored {scene} ({sample_index}/{len(samples)})", flush=True)

    summary = {
        row: {"mean_image_spearman": float(np.mean(results[row]["spearman"])),
              "mean_image_mae_m": float(np.mean(results[row]["mae_m"]))}
        for row in rows
    }
    ladder = [summary[f"order_{order}"]["mean_image_mae_m"] for order in (5, 3, 1)]
    mean_mae = summary["train_mean_map"]["mean_image_mae_m"]
    save_examples(examples, cache_root)
    write_json(VAL_JSON, {
        "split": "off3/val", "n_images": len(samples), "train_mean_map_n_images": 4800,
        "convention": convention,
        "mae": "mean of per-image 256x512 z-depth MAE, cos(latitude) x valid mask weighted",
        "upsampling": "bilinear align_corners=False on range, then multiply by max absolute native ray component",
        "metric_source": "experiments/geoprior_20261208/support_baseline.py",
        "order5_below_train_mean_map": ladder[0] < mean_mae,
        "mae_increases_as_order_drops_5_3_1": ladder[0] < ladder[1] < ladder[2],
        "win": 1 if ladder[0] < mean_mae and ladder[0] < ladder[1] < ladder[2] else 0,
        "summary": summary,
        "sample_index": samples,
        "per_image": results,
        "example_sample_indices": sorted(examples_wanted),
    })
    print(json.dumps(json.loads(VAL_JSON.read_text())["summary"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("search", "val", "all"))
    phase = parser.parse_args().phase
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ambi_root = Path(os.environ["AMBI_ROOT"])
    cache_root = Path(os.environ["AMBI_CACHE"])
    if "REPLICA_ROOT" not in os.environ or os.environ.get("R0422_SPLIT", "off3") != "off3":
        raise ValueError("Set REPLICA_ROOT and use the off3 split")
    if phase in ("search", "all") and not search(ambi_root, cache_root):
        return
    if phase in ("val", "all"):
        validate(ambi_root, cache_root)


if __name__ == "__main__":
    main()
