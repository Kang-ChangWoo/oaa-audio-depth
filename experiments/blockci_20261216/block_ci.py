#!/usr/bin/env python3
"""Recompute the manuscript's paired MAE intervals on CPU using stored scores."""

import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_DIR = Path(os.environ.get("DEVB_DATA_DIR", "."))  # off-repo devB run folders; set DEVB_DATA_DIR on the machine, never commit the path
DEVB_RUNS = DATA_DIR / "devB_acoustic_prior/runs"
GEO_RESULTS = Path("experiments/geoprior_20261208/results")
READ_RESULTS = Path("experiments/readrows_20261215/results")
DRAFT = "docs/HEAR360_DIAGNOSTIC_DRAFT.md"
CLAIMS = "paper/CLAIMS.md"
N_RESAMPLES, SEED, N_YAWS = 5000, 0, 4


@dataclass(frozen=True)
class Scores:
    path: Path
    name: str
    field: str = "per_image_mae_m"
    run_key: str = ""

    @property
    def label(self):
        if self.run_key:
            return f"{self.name}#test/{self.run_key}/per_image/{self.field}"
        return self.name

    def read(self, module_name):
        data = read_json(self.path)
        if self.run_key:
            if data["status"] != "VALID":
                raise ValueError(f"{self.name} did not pass its scorer gates")
            values = data["test"][self.run_key]["per_image"][self.field]
            # layout_prior_test.py::predict checks sequential idx before storing arrays.
            return list(range(len(values))), values
        if data["split"] != "test" or data["data_module"] != module_name:
            raise ValueError(f"Wrong split or dataset in {self.name}")
        values = data[self.field]
        if len(values) != data["n"]:
            raise ValueError(f"Invalid score count in {self.name}")
        return data["idx"], values

    def markdown(self):
        if self.path.is_absolute():
            return f"`{self.name}`"
        tag = f"{self.path.name} / {self.field}" if self.run_key else self.path.name
        return f"[`{tag}`](../../../{self.path})"


def geo(run):
    path = GEO_RESULTS / f"{run}__perimage_test_best.json"
    return Scores(path, str(path))


def devb(run):
    return Scores(DEVB_RUNS / run / "perimage_test_best.json", run)


def retrieval(run, field):
    path = READ_RESULTS / "row8.json"
    return Scores(path, str(path), field, run)


@dataclass(frozen=True)
class Contrast:
    name: str
    minuend: Scores | None
    subtrahend: Scores | None
    sources: tuple[str, ...]
    quoted: tuple[float, float, float]
    yardsticks: tuple[float, ...] = ()
    dataset: str = "Replica"
    unavailable: str = ""


CTRL_W8 = geo("geoF_ctrl_det_s0")
CTRL_W4_S0 = geo("geoF_ctrlw4_det_s0")
CTRL_W4_S1 = geo("geoF_ctrlw4_det_s1")
A_SCRATCH = geo("geoA_a1_p01_det_s0")
A_FROZEN = geo("geoA_a2_p01_det_s0")
A_FINETUNED = geo("geoA_a3_p01_det_s0")
ROW11 = str(READ_RESULTS / "row11.json")

# Each entry follows the sign of the quoted contrast. The preregistered or
# explicitly cited yardsticks are signed in that same direction for harm rows.
CONTRASTS = (
    Contrast("B scratch warm-up 4, seed 1 minus seed 0",
             devb("devB_S_p100_s1"), devb("devB_S_p100_s0"),
             (f"{DRAFT}:29", f"{CLAIMS}:15"), (.0138, .0119, .0157)),
    Contrast("Constant phase planes vs scratch, warm-up 8", CTRL_W8,
             geo("geoF_ipdmean_det_s0"), (f"{DRAFT}:32,94,131", f"{CLAIMS}:15"),
             (.0089, .0069, .0110)),
    Contrast("Replica retrieval minus audio, seed 0",
             retrieval("geoF_ctrlw4_det_s0", "prior"), retrieval("geoF_ctrlw4_det_s0", "audio"),
             (f"{DRAFT}:85", f"{CLAIMS}:17"), (.119, .113, .124), (.014,)),
    Contrast("Replica retrieval minus audio, seed 1",
             retrieval("geoF_ctrlw4_det_s1", "prior"), retrieval("geoF_ctrlw4_det_s1", "audio"),
             (f"{DRAFT}:85", f"{CLAIMS}:17"), (.106, .101, .111), (.014,)),
    Contrast("MP3D retrieval minus audio, oaa_r8_fin", None, devb("ref_mp3d_oaa_r8_fin"),
             (f"{DRAFT}:85", f"{CLAIMS}:17", ROW11), (.049, .047, .051), (.0186,), "MP3D",
             "The prior's per-image scores are absent. Row 11 JSON stores summary statistics."),
    Contrast("MP3D retrieval minus audio, oaa_r8_yf", None, None,
             (f"{DRAFT}:85", f"{CLAIMS}:17", ROW11), (.061, .059, .064), (.0186,), "MP3D",
             "Both per-image arrays are absent. Row 11 JSON stores summary statistics."),
    Contrast("Frozen pretrained decoder vs scratch, 10% pairs", A_SCRATCH, A_FROZEN,
             (f"{DRAFT}:118",), (.0125, .0082, .0169), (.010,)),
    Contrast("Fine-tuned pretrained decoder vs scratch, 10% pairs", A_SCRATCH, A_FINETUNED,
             (f"{DRAFT}:119",), (.0113, .0075, .0153), (.010,)),
    Contrast("Frozen vs fine-tuned pretrained decoder, 10% pairs", A_FINETUNED, A_FROZEN,
             (f"{DRAFT}:119",), (.0012, -.0032, .0053)),
    Contrast("Raw phase vs scratch, warm-up 8", CTRL_W8, geo("geoF_ipd_det_s0"),
             (f"{DRAFT}:93,130", f"{CLAIMS}:13"), (-.0455, -.0498, -.0412), (-.0089, -.0652)),
    Contrast("Relative-pose attention vs scratch, warm-up 8", CTRL_W8,
             geo("geoF_relpose_det_s0"), (f"{DRAFT}:97,132", f"{CLAIMS}:13"),
             (.0039, .0020, .0058), (.0089, .010)),
    Contrast("Weighted bilinear IPD vs scratch, warm-up 8", CTRL_W8,
             geo("geoF_ipdw_det_s0"), (f"{DRAFT}:95,133",), (-.0280, -.0315, -.0245)),
    Contrast("Weighted nearest IPD vs scratch, warm-up 4", CTRL_W4_S0,
             geo("geoF_ipdwnw4_det_s0"), (f"{DRAFT}:96,134",), (.0009, -.0013, .0032), (.014,)),
    Contrast("Short-window STFT vs scratch, warm-up 8", CTRL_W8, geo("geoF_dual_det_s0"),
             (f"{DRAFT}:135",), (.0132, .0107, .0157), (.0089, .014, .0652)),
    Contrast("Short-window STFT vs scratch, warm-up 4 seed 0", CTRL_W4_S0,
             geo("geoF_dualw4_det_s0"), (f"{DRAFT}:98,136", f"{CLAIMS}:13"),
             (.0073, .0053, .0092), (.014, .0183)),
    Contrast("Short-window STFT vs scratch, warm-up 4 seed 1", CTRL_W4_S1,
             geo("geoF_dualw4_det_s1"), (f"{DRAFT}:98,136", f"{CLAIMS}:13"),
             (-.0039, -.0069, -.0010), (-.014, -.0183)),
    Contrast("Geometric pretext vs plain masking, standard rate", devb("devB_B0v2a_p100_s0"),
             devb("devB_B1v2a_p100_s0"), (f"{DRAFT}:145",), (.037, .033, .040), (.0138,)),
    Contrast("Pooled SSL vs scratch, warm-up 8 seed 0", CTRL_W8, devb("devB_B1v2a_wu8_p100_s0"),
             (f"{DRAFT}:148", f"{CLAIMS}:14"), (.0106, .0085, .0127), (.0089, .0652)),
    Contrast("Pooled SSL vs scratch, warm-up 8 seed 1 (companion pair)",
             devb("devB_S_wu8_p100_s1"), devb("devB_B1v2a_wu8_p100_s1"),
             (f"{DRAFT}:148", f"{CLAIMS}:14", "devB RUNS.md, verdict 17"),
             (.0762, .0715, .0812), (.0089, .0652)),
    Contrast("MP3D SSL vs scratch, seed 0", devb("devB_S_mp3d_s0"), devb("devB_B1v2a_mp3d_s0"),
             (f"{DRAFT}:149", f"{CLAIMS}:14"), (-.0044, -.0066, -.0022), dataset="MP3D"),
)


@cache
def read_json(path):
    return json.loads((REPO / path).read_text())


def verified_index(module, split, n_images):
    samples = module._index(split)
    if len(samples) != n_images:
        raise ValueError(f"Unexpected index length for {module.__name__} {split}: {len(samples)}")
    seen = set()
    for i in range(0, len(samples), N_YAWS):
        scene, step = samples[i]
        position = (scene, step // N_YAWS)
        expected = [(scene, step + yaw) for yaw in range(N_YAWS)]
        if step % N_YAWS or samples[i:i + N_YAWS] != expected or position in seen:
            raise ValueError(f"{module.__name__} {split} has no complete yaw block at idx {i}")
        seen.add(position)
    return samples


def bootstrap(values):
    rng = np.random.default_rng(SEED)
    n = len(values)
    draws = rng.integers(0, n, size=(N_RESAMPLES, n))
    means = values[draws].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def relation(interval, point):
    lo, hi = interval
    if lo > point:
        return "above"
    if hi < point:
        return "below"
    return "includes"


def analyse(contrast, samples, module_name, unavailable=""):
    n = len(samples) if samples is not None else None
    quoted_mean, *quoted_ci = contrast.quoted
    files = [score.label if score else None for score in (contrast.minuend, contrast.subtrahend)]
    result = {
        "contrast": contrast.name, "dataset": contrast.dataset, "split": "test",
        "files": {"minuend": files[0], "subtrahend": files[1]}, "sources": contrast.sources,
        "n_images": n, "n_positions": n // N_YAWS if n is not None else None,
        "quoted_mean_m": quoted_mean, "quoted_image_ci95_m": quoted_ci,
        "yardsticks_m": contrast.yardsticks,
    }
    reason = contrast.unavailable or unavailable
    if reason:
        return {**result, "mean_m": None, "image_ci95_m": None, "block_ci95_m": None,
                "verdict": "not computable", "reason": reason}

    idx_a, a = contrast.minuend.read(module_name)
    idx_b, b = contrast.subtrahend.read(module_name)
    if idx_a != idx_b or idx_a != list(range(n)) or len(a) != n or len(b) != n:
        raise ValueError(f"Mismatched paired order or incomplete index for {contrast.name}")
    differences = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if differences.shape != (n,) or not np.isfinite(differences).all():
        raise ValueError(f"Invalid per-image scores for {contrast.name}")
    mean = float(differences.mean())
    if abs(mean - quoted_mean) > .0005:
        raise ValueError(f"Mean does not reproduce the quoted contrast for {contrast.name}")

    # With four complete views per position, bootstrap means of whole blocks
    # equal the means of all images in those sampled blocks.
    position_means = differences.reshape(-1, N_YAWS).mean(axis=1)
    image_ci = bootstrap(differences)
    block_ci = bootstrap(position_means)
    relations = [
        {"threshold_m": point, "image": relation(image_ci, point),
         "block": relation(block_ci, point)}
        for point in (0., *contrast.yardsticks)
    ]
    changed = any(item["image"] != item["block"] for item in relations)
    scenes = np.array([scene for scene, _ in samples])
    return {**result, "mean_m": mean, "image_ci95_m": image_ci, "block_ci95_m": block_ci,
            "relations": relations, "verdict": "changed" if changed else "kept",
            "scene_mean_m": {scene: float(differences[scenes == scene].mean())
                             for scene in sorted(set(scenes))}}


def interval_text(interval):
    return f"[{interval[0]:+.5f}, {interval[1]:+.5f}]"


def markdown(report):
    lines = [
        "WIN: 0", "", "# Receiver-position block intervals", "",
        "Paired test MAE is in metres. Each contrast uses minuend minus subtrahend in the listed "
        "file order. Both 95% percentile intervals use 5,000 resamples with seed 0. The image "
        "bootstrap samples paired image differences. The block bootstrap samples receiver "
        "positions with all four views together. This measures test-sample uncertainty for "
        "fixed checkpoints.", "",
        "The analysis verifies the actual loader indices before grouping. Replica `off3` test "
        "and validation each have 300 four-yaw positions in three scenes. MP3D test has 900 "
        "four-yaw positions in nine scenes, in the order of the committed test keys. Each "
        "group has one scene, one receiver position and yaw slots 0–3. The Row 8 JSON stores "
        "both arms under each run key. The scorer checks sequential image indices before saving.", "",
        "The verdict compares each interval's relation to zero and to the applicable yardsticks "
        "recorded in `block_ci.json`. The warm-up-eight SSL seed-one companion uses the source "
        "interval from verdict 17 to check the joint two-seed statement. The claim table repeats "
        "draft contrasts without quoting additional intervals.", "",
        "| Contrast | Files (minuend, subtrahend) | n images | n positions | Mean (m) | Image 95% CI (m) | Block 95% CI (m) | Verdict |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for contrast, row in zip(CONTRASTS, report["rows"], strict=True):
        files = [score.markdown() if score else "per-image scores unavailable"
                 for score in (contrast.minuend, contrast.subtrahend)]
        if contrast.unavailable:
            files.append(f"[aggregate only](../../../{ROW11})")
        if row["verdict"] == "not computable":
            mean = f"{row['quoted_mean_m']:+.3f} (quoted)"
            lo, hi = row["quoted_image_ci95_m"]
            image, block, verdict = f"[{lo:+.3f}, {hi:+.3f}] (quoted)", "—", "not computable"
        else:
            mean = f"{row['mean_m']:+.5f}"
            image, block = interval_text(row["image_ci95_m"]), interval_text(row["block_ci95_m"])
            verdict = row["verdict"]
        lines.append(f"| {contrast.name} | {'<br>'.join(files)} | {row['n_images'] or '—'} | "
                     f"{row['n_positions'] or '—'} | {mean} | {image} | {block} | {verdict} |")

    lines += ["", "## Verdict changes", ""]
    for row in report["rows"]:
        if row["verdict"] == "changed":
            changes = []
            for item in row["relations"]:
                if item["image"] != item["block"]:
                    threshold = f"{item['threshold_m']:+.4f} m" if item["threshold_m"] else "zero"
                    changes.append(f"{threshold} ({item['image']} → {item['block']})")
            lines.append(f"- **{row['contrast']}.** Image {interval_text(row['image_ci95_m'])}, "
                         f"block {interval_text(row['block_ci95_m'])}. "
                         f"Changed relation to {', '.join(changes)}.")
    if not report["changed"]:
        lines.append("None among computable contrasts.")

    lines += ["", "## Scene-level results", "",
              "Replica test has three scene clusters, too few clusters for an interval. "
              "MP3D test has nine scenes. Scene means are descriptive for both datasets.", ""]
    for row in report["rows"]:
        if "scene_mean_m" in row:
            scene_text = ", ".join(f"{scene} {value:+.5f}" for scene, value in row["scene_mean_m"].items())
            lines.append(f"- {row['contrast']} ({len(row['scene_mean_m'])} scenes, m) — {scene_text}.")
    return "\n".join(lines) + "\n"


def main():
    os.environ["R0422_SPLIT"] = "off3"
    os.environ.setdefault("REPLICA_ROOT", str(DATA_DIR / "replica_0422_lite"))
    os.environ.setdefault("MP3D_ROOT", str(DATA_DIR / "matterport3d_0303renew"))
    os.environ["MP3D_KEYS"] = str(REPO / "splits/mp3d")
    sys.path.insert(0, str(REPO))
    import data_0422
    import data_mp3d

    replica_test = verified_index(data_0422, "test", 1200)
    replica_val = verified_index(data_0422, "val", 1200)
    mp3d_unavailable = ""
    try:
        mp3d_test = verified_index(data_mp3d, "test", 3600)
    except ValueError as exc:
        mp3d_unavailable = str(exc)
        mp3d_test = None

    rows = []
    for contrast in CONTRASTS:
        if contrast.dataset == "MP3D":
            rows.append(analyse(contrast, mp3d_test, "data_mp3d", mp3d_unavailable))
        else:
            rows.append(analyse(contrast, replica_test, "data_0422"))

    verified_splits = {"replica_test": replica_test, "replica_val": replica_val, "mp3d_test": mp3d_test}
    report = {
        "n_resamples": N_RESAMPLES, "seed": SEED, "confidence_level": .95,
        "rng": "numpy.random.default_rng", "interval": "percentile", "block": "idx // 4",
        "index_verification": {
            key: {"n_images": len(index), "n_positions": len(index) // N_YAWS,
                  "images_per_scene": Counter(scene for scene, _ in index)}
            if index is not None else {"reason": mp3d_unavailable}
            for key, index in verified_splits.items()
        },
        "scene_interval": {"replica_test": {"n_scenes": 3, "ci95_m": None,
                                            "reason": "too few clusters for an interval"}},
        "rows": rows, "changed": [row["contrast"] for row in rows if row["verdict"] == "changed"],
    }
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    report_md = markdown(report)
    (output / "block_ci.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "block_ci.md").write_text(report_md)
    print(report_md.split("\n## Scene-level results", 1)[0], end="")


if __name__ == "__main__":
    main()
