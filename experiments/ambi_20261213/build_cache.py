"""Build the Replica order-5 prefix and data_0422 depth caches on CPU."""

import hashlib
import json
import mmap
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import data_0422 as data


CHANNELS = 36
CACHE_SAMPLES = 4096
EXPECTED_STEPS = 400
WORKERS = 6


def file_md5(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def verify_depth(dataset, depth, scene, n_steps):
    checked = []
    for step in (0, n_steps // 2 - 3, n_steps - 1):
        expected_depth, expected_mask = dataset._depth(scene, step)
        actual = depth[step]
        np.testing.assert_array_equal(actual, expected_depth[0].numpy())
        np.testing.assert_array_equal(actual > 0, expected_mask[0].numpy().astype(bool))
        checked.append(step)
    return checked


def build_scene(scene, split, ambi_root, cache_root):
    dataset = data._Base(split)
    steps = [step for name, step in dataset.samples if name == scene]
    if steps != list(range(EXPECTED_STEPS)):
        raise ValueError(f"{scene}: expected {EXPECTED_STEPS} contiguous steps")

    audio_dir = ambi_root / scene / "ambi5_npy"
    depth_dir = Path(data.ROOT) / scene / "erp_depth"
    audio_paths = [audio_dir / f"ambi5_{step:03d}_original.npy" for step in steps]
    depth_paths = [depth_dir / f"erp_depth_{step:03d}.npy" for step in steps]
    for paths, directory, pattern in (
        (audio_paths, audio_dir, "ambi5_*_original.npy"),
        (depth_paths, depth_dir, "erp_depth_*.npy"),
    ):
        if set(paths) != set(directory.glob(pattern)):
            raise ValueError(f"{scene}: incorrect {directory.name} source set")

    shapes = {"ambi5": (len(steps), CHANNELS, CACHE_SAMPLES),
              "depth": (len(steps), data.H, data.W)}
    finals = {key: cache_root / f"{scene}_{key}.npy" for key in shapes}
    temps = {key: path.with_suffix(".npy.part") for key, path in finals.items()}

    try:
        audio = np.lib.format.open_memmap(temps["ambi5"], mode="w+", dtype=np.float32,
                                          shape=shapes["ambi5"])
        depth = np.lib.format.open_memmap(temps["depth"], mode="w+", dtype=np.float32,
                                          shape=shapes["depth"])
        for step, audio_path, depth_path in zip(steps, audio_paths, depth_paths, strict=True):
            source = np.load(audio_path, mmap_mode="r", allow_pickle=False)
            if source.dtype != np.float64 or source.ndim != 2 or source.shape[0] != CHANNELS:
                raise ValueError(f"Unexpected source dtype or dimensions in {audio_path.name}")
            if source.shape[1] < CACHE_SAMPLES:
                raise ValueError(f"Short Ambisonic recording in {audio_path.name}")
            # Skip the unused tail between channel prefixes during filesystem readahead.
            source._mmap.madvise(mmap.MADV_RANDOM)
            audio[step] = source[:, :CACHE_SAMPLES]
            normalized, valid = data._load_depth(depth_path)
            actual = normalized[0].numpy()
            if not np.array_equal(actual > 0, valid[0].numpy().astype(bool)):
                raise ValueError(f"{scene}/{step}: mask cannot be reconstructed from cached depth")
            depth[step] = actual
        audio.flush()
        depth.flush()
        del audio, depth
        with_depth = np.load(temps["depth"], mmap_mode="r", allow_pickle=False)
        checked = verify_depth(dataset, with_depth, scene, len(steps))
        del with_depth
        files = {
            key: {
                "file": finals[key].name,
                "shape": list(shape),
                "dtype": "float32",
                "source_file_count": len(steps),
                "bytes": temps[key].stat().st_size,
                "md5": file_md5(temps[key]),
            }
            for key, shape in shapes.items()
        }
        for key in shapes:
            temps[key].replace(finals[key])
    finally:
        for path in temps.values():
            path.unlink(missing_ok=True)

    print(f"{scene}: {len(steps)} Ambisonic and depth samples verified and published", flush=True)
    return scene, {"split": split, "depth_equality_checked_steps": checked, "files": files}


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ambi_root = Path(os.environ["AMBI_ROOT"])
    cache_root = Path(os.environ["AMBI_CACHE"])
    # The explicit lookup also prevents falling back to the data module's relative default.
    os.environ["REPLICA_ROOT"]
    cache_root.mkdir(parents=True, exist_ok=True)

    if os.environ.get("R0422_SPLIT", "off3") != "off3":
        raise ValueError("The cache uses the Replica off3 split")
    splits = {split: data._scenes(split) for split in ("train", "val", "test")}
    if [len(scenes) for scenes in splits.values()] != [12, 3, 3]:
        raise ValueError(f"Expected the 18 Replica off3 scenes, found {splits}")
    scene_splits = {scene: split for split, scenes in splits.items() for scene in scenes}
    # Start with the four X1 training scenes so convention scoring can use completed caches.
    first = ["apartment_0", "frl_apartment_0", "office_0", "room_0"]
    scene_order = first + [scene for scene in scene_splits if scene not in first]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = [pool.submit(build_scene, scene, scene_splits[scene], ambi_root, cache_root)
                for scene in scene_order]
        scenes = dict(job.result() for job in jobs)

    manifest = {
        "ambisonic_sample_rate_hz": data.SR,
        "ambisonic_sample_slice": [0, CACHE_SAMPLES],
        "depth_source": "REPLICA_ROOT via data_0422._load_depth",
        "depth_units": f"z-depth divided by {data.MAX_DEPTH:g} m and clamped to [0, 1]",
        "valid_mask": "cached_depth > 0",
        "scenes": scenes,
    }
    target = cache_root / "manifest.json"
    temp = target.with_suffix(".json.part")
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(target)
    print(f"{target.name}: {len(scenes)} scenes, {sum(len(s['files']) for s in scenes.values())} files")


if __name__ == "__main__":
    main()
