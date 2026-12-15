import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import score
from .echo_features import BINS, BIN_METRES, HOP, WIN, log_envelope
from .fit import correct, partner_indices
from .forward import DELTA_GRID, GRID, EchoForward, corrected_depth, make_model, parameter_count
from .predict import image_mae


class EchoFitTest(unittest.TestCase):
    def test_envelope_centres_on_train_direct_origin_plus_round_trip_delay(self):
        origin, delay = 49, 24
        wave = torch.zeros(8, origin + HOP * (BINS - 1) + WIN // 2)
        wave[3, origin + delay * HOP] = 1
        envelope = log_envelope(wave, origin)
        self.assertEqual(envelope.shape, (8, 4, BINS))
        self.assertEqual(envelope[3].argmax(dim=-1).tolist(), [delay] * 4)
        self.assertGreater(float(envelope[3].max()), float(envelope[2].max()))

    def test_single_ray_range_and_physical_left_ear(self):
        model = EchoForward(max_depth=10.0)
        row, col = 40, 11
        el = (row + 0.5) * math.pi / GRID[0] - math.pi / 2
        az = (col + 0.5) * 2 * math.pi / GRID[1] - math.pi
        factor = max(abs(math.cos(el) * math.sin(az)), abs(math.sin(el)),
                     abs(math.cos(el) * math.cos(az)))
        depth = torch.zeros(1, 1, *GRID)
        # This oblique ray is closest to the left of slot 1, whose physical heading is 270°.
        depth[0, 0, row, col] = 18.25 * BIN_METRES * factor / 10
        with torch.no_grad():
            model.ear_coeffs[0, :, 1] = 4
            radius = model.ranges(depth)
            energy = torch.ones(1, GRID[0] * GRID[1], 4)
            hist = model.splat(radius, energy, model.ear_power()).view(1, 8, 4, BINS)
        self.assertEqual(hist[0, :, 0, 18].argmax().item(), 2)  # slot 1 left
        self.assertEqual(hist[0, 2, 0].argmax().item(), 18)
        self.assertEqual(hist.sum((0, 1, 2)).nonzero().flatten().tolist(), [18, 19])
        self.assertAlmostEqual(float(hist[0, 2, 0, 19] / hist[0, 2, 0, 18]), 1 / 3, places=5)

    def test_capacity_and_shuffled_directions(self):
        model = make_model("S", 10)
        shuffled = make_model("S-dirshuf", 10)
        generic = make_model("C-gen", 10)
        self.assertLessEqual(parameter_count(model), 200_000)
        self.assertEqual(parameter_count(model), parameter_count(shuffled))
        self.assertLess(abs(parameter_count(generic) / parameter_count(model) - 1), 0.05)
        torch.testing.assert_close(model.z_factor, shuffled.z_factor)
        self.assertFalse(torch.equal(model.basis, shuffled.basis))

    def test_correction_bilinear_wrap_and_gradient(self):
        torch.manual_seed(0)
        depth = torch.ones(2, 1, *GRID)
        delta = (torch.randn(2, 1, *DELTA_GRID) * 0.1).requires_grad_()
        padded = F.pad(delta, (1, 1, 0, 0), mode="circular")
        expected = F.interpolate(padded, size=(64, 144), mode="bilinear", align_corners=False)
        expected = expected[..., 8:-8].exp()
        actual = corrected_depth(depth, delta)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), delta)[0],
                                   torch.autograd.grad(expected.sum(), delta)[0])
        torch.testing.assert_close(corrected_depth(depth, torch.zeros_like(delta)), depth)

    def test_correction_does_not_update_renderer(self):
        model = EchoForward(10).requires_grad_(False)
        depth = torch.full((1, 1, *GRID), 0.2)
        echo = model(depth)[0] + 0.1
        params = [value.clone() for value in model.parameters()]
        delta, first = correct(model, depth, echo, strength=1.0, steps=2)
        self.assertTrue(torch.isfinite(delta).all())
        self.assertFalse(torch.equal(delta, first))
        for before, after in zip(params, model.parameters(), strict=True):
            torch.testing.assert_close(before, after)

    def test_partner_is_seeded_same_scene_and_different_position(self):
        samples = [(scene, i) for scene in ("a", "b", "c") for i in range(12)]
        partners = partner_indices(samples)
        self.assertEqual(sorted(partners.tolist()), list(range(len(samples))))
        torch.testing.assert_close(partners, partner_indices(samples))
        for (scene, front), idx in zip(samples, partners.tolist(), strict=True):
            other_scene, other_front = samples[idx]
            self.assertEqual(scene, other_scene)
            self.assertEqual(front % 4, other_front % 4)
            self.assertNotEqual(front // 4, other_front // 4)

    def test_image_metric_is_masked_cosine_latitude_mae_in_metres(self):
        gt = torch.zeros(1, 1, 4, 2)
        base = torch.tensor([[[[1.0, 1.0], [0.2, 0.2], [0.0, 0.0], [0.0, 0.0]]]])
        mask = torch.tensor([[[[1, 0], [1, 1], [0, 0], [0, 0]]]])
        pole, central = math.cos(3 * math.pi / 8), math.cos(math.pi / 8)
        expected = (pole * 10 + 2 * central * 2) / (pole + 2 * central)
        self.assertAlmostEqual(float(image_mae(base, gt, mask, 10)), expected, places=6)

    def test_registered_readings_use_strict_thresholds_and_all_scenes(self):
        def pair(gain, low, third=0.02):
            return {"mean_diff_m": gain, "ci95_m": [low, 0.03],
                    "per_scene": {name: {"mean_diff_m": value}
                                  for name, value in zip("abc", (0.02, 0.02, third), strict=True)}}

        comparisons = {"d0 vs corrected": pair(0.015, 0.011),
                       "E-shuf vs corrected": pair(0.003, 0.001)}
        self.assertEqual(score.registered_reading(comparisons, "corrected"), "R1")
        comparisons["d0 vs corrected"] = pair(0.014, 0.010)
        self.assertEqual(score.registered_reading(comparisons, "corrected"), "R2")
        comparisons["E-shuf vs corrected"] = pair(0.003, 0.001, third=0)
        self.assertEqual(score.registered_reading(comparisons, "corrected"), "CLOSED")

    def test_failed_gate_publishes_invalid_before_exit_without_loading_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "echofit_cache"
            cache.mkdir()
            (cache / "fit.json").write_text(json.dumps({"gates": {"a": {"passed": False}}}))
            with (patch.object(score, "output_root", return_value=root),
                  patch.object(score, "read_index", return_value={"checkpoint_sha256": "fixture"}),
                  patch.object(score, "load_targets", side_effect=AssertionError("targets accessed")),
                  self.assertRaises(SystemExit) as error):
                score.main()
            self.assertEqual(error.exception.code, 3)
            for name in ("scores", "gates"):
                result = root / "results" / f"e1_{name}.json"
                self.assertEqual(json.loads(result.read_text())["status"], "INVALID")


if __name__ == "__main__":
    unittest.main()
