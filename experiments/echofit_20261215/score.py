"""Publish the paired full-resolution E1 scores, or INVALID when a gate fails."""
from contextlib import redirect_stdout
from io import StringIO
import itertools
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from experiments.ambi_20261213.score_pair import compare
from experiments.sphfield_20261214 import score_readout
from .echo_features import output_root, write_json
from .fit import OUTCOMES, load_targets, score_depths
from .predict import depth_batches
from .train import read_index

PAIRS = (("d0", "corrected"), ("d0", "E-shuf"), ("d0", "S-dirshuf"), ("d0", "C-gen"),
         ("E-shuf", "corrected"), ("E-shuf", "S-dirshuf"), ("E-shuf", "C-gen"),
         ("corrected", "S-dirshuf"), ("corrected", "C-gen"))


class CachedReference(Dataset):
    """Expose cached d0 and targets to the original reference gate's score_split."""
    def __init__(self, depth, gt, mask, samples):
        self.depth, self.gt, self.mask, self.samples = depth, gt, mask, samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return {"idx": idx, "spec": self.depth[idx].float(),
                "depth": self.gt[idx], "mask": self.mask[idx]}


def archived_test_gate(base, gt, mask, samples, index, device):
    dataset = CachedReference(base, gt, mask, samples)

    def loader(split, batch_size, shuffle, workers, mode):
        if (split, shuffle, mode) != ("test", False, "r8"):
            raise ValueError("expected the registered archived test gate")
        return DataLoader(dataset, batch_size=batch_size, num_workers=0)

    def identity(spec, view_poses):
        return spec

    identity.poses = ()
    dm = SimpleNamespace(H=gt.size(-2), W=gt.size(-1), loader=loader)
    args = {"run_name": index["reference_run"], "max_depth": index["max_depth"]}
    # Reuse the archived test check and its score_split call. Route its failure report into
    # our own result and suppress the metric print in the shared gate.
    failed = {}
    with (patch.object(score_readout, "write_report", lambda name, data: failed.update(data)),
          redirect_stdout(StringIO())):
        try:
            return score_readout.reference_gate(identity, dm, args, index["checkpoint_sha256"],
                                                device)
        except SystemExit as exc:
            if exc.code != 3:
                raise
            return {"passed": False, "reason": "archived test reference mismatch", **failed}


def paired(scores, samples):
    out = {}
    for a, b in PAIRS:
        result = compare(scores[a], scores[b], nboot=10000, seed=0, samples=samples)
        result.pop("go_bar")
        out[f"{a} vs {b}"] = result
    return out


def favourable(pair, gain, lower):
    scenes = pair["per_scene"]
    return (pair["mean_diff_m"] > gain and pair["ci95_m"][0] > lower and len(scenes) == 3
            and all(scene["mean_diff_m"] > 0 for scene in scenes.values()))


def registered_reading(pairs, arm):
    vs_base = pairs[f"d0 vs {arm}"]
    if favourable(vs_base, 0.014, 0.010):
        return "R1"
    vs_shuffled = pairs[f"E-shuf vs {arm}"]
    if favourable(vs_base, 0, 0) and favourable(vs_shuffled, 0, 0):
        return "R2"
    return "CLOSED"


def collect(cache, split, base, gt, mask, samples, index, device):
    with np.load(cache / f"delta_{split}.npz", allow_pickle=False) as deltas:
        if set(deltas.files) != set(OUTCOMES):
            raise ValueError("missing registered corrections")
        corrections = {name: torch.from_numpy(deltas[name]) for name in OUTCOMES}
    errors = score_depths(base, gt, mask, index["max_depth"], device, corrections)
    result = {}
    for name, values in errors.items():
        entry = {"split": split, "n": len(values), "idx": list(range(len(values))),
                 "mae_m": sum(values) / len(values), "per_image_mae_m": values}
        entry["per_scene"] = score_readout.scene_scores(entry, samples)
        result[name] = entry
    return {"arms": result, "paired": paired(result, samples)}


def main():
    import data_0422 as dm

    root = output_root()
    cache, results = root / "echofit_cache", root / "results"
    if any((results / f"e1_{name}.json").exists() or (results / f"e1_{name}.json").is_symlink()
           for name in ("scores", "gates")):
        raise FileExistsError("E1 results already exist")
    index = read_index(cache, smoke=False)
    fit = json.loads((cache / "fit.json").read_text())
    gates = fit.pop("gates")
    report = {"split_policy": "off3", "bootstrap_draws": 10000, "bootstrap_seed": 0,
              "checkpoint_sha256": index["checkpoint_sha256"], **fit}
    if all(gate["passed"] for gate in gates.values()):
        device = "cuda"
        val_samples, test_samples = (index["samples"][split] for split in ("val", "test"))
        gt, mask = load_targets(dm, "test", test_samples)
        d0 = torch.cat([batch for _, batch in depth_batches(cache, "test")])
        report["archived_test_reference_check"] = archived_test_gate(d0, gt, mask, test_samples,
                                                                     index, device)
        base = zip(itertools.count(0, 16), d0.split(16))
        test = collect(cache, "test", base, gt, mask, test_samples, index, device)
        del d0, gt, mask
        gt, mask = load_targets(dm, "val", val_samples)
        val = collect(cache, "val", depth_batches(cache, "val"), gt, mask, val_samples, index, device)
        readings = {arm: registered_reading(test["paired"], arm)
                    for arm in ("corrected", "S-dirshuf", "C-gen")}
        report.update({"reading": readings["corrected"], "control_readings": readings,
                       "c_gen_at_least_as_good": test["paired"]["corrected vs C-gen"]["mean_diff_m"] >= 0,
                       "splits": {"val": val, "test": test}})
    valid = all(gate["passed"] for gate in gates.values())
    if not valid:
        report["reading"] = "INVALID"
    report["status"] = "VALID" if valid else "INVALID"
    write_json(results / "e1_gates.json", {"status": report["status"], "gates": gates})
    write_json(results / "e1_scores.json", report)
    if not valid:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
