"""CPU coverage for T1, using a small OAA and synthetic inputs."""
import io
import math
import unittest

import numpy as np
import torch

from experiments.ambi_20261213.sh import beam_matrix
from model.oaa import OAAv2Depth, _POOL8, _dir_pe, _yaw_rot_inv
from .readout import ARMS, DepthModel, FrozenOAA, Readout, count_params, sh_basis
from .train_readout import train_step


class ReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(0)
        self.poses = tuple(_POOL8)
        self.spec = torch.rand(1, 8, 32, 64)

    @staticmethod
    def tiny_model():
        return OAAv2Depth(C=16, rounds=1, lh=4, lw=8, enc_res=(32, 64), nviews=8,
                          stem_stride1=True, dec_deep=False)

    def test_wrapper_exact_token_boundary_and_depth(self):
        model = self.tiny_model()
        frozen = FrozenOAA(model, self.poses).train()
        captured = []
        hook = model.ray_mic.register_forward_pre_hook(lambda _, args: captured.append(args[1]))
        with torch.no_grad():
            native = model(self.spec, view_poses=self.poses)
        hook.remove()
        tokens = frozen.tokens(self.spec)
        self.assertEqual(tokens.grid.shape, (1, 8, 4, 8, 16))
        self.assertEqual(tokens.poses, self.poses)
        torch.testing.assert_close(tokens.flat(), captured[0], rtol=0, atol=0)
        actual = frozen.reference_depth(tokens)
        self.assertLess((actual - native).abs().max().item(), 1e-5)
        self.assertFalse(frozen.training)
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
        self.assertFalse(tokens.grid.requires_grad)

    def test_n3d_values_and_rig_rotation(self):
        dirs = _dir_pe(4, 8, "cpu")[:, :3].double()
        basis = sh_basis(dirs, self.poses)
        local = torch.stack([_yaw_rot_inv(dirs, yaw) for yaw, _ in self.poses], dim=1)
        expected = beam_matrix(local[..., [2, 0, 1]].numpy(), order=2)
        np.testing.assert_allclose(basis.numpy(), expected, rtol=0, atol=4e-7)

        rotated_poses = tuple((yaw + math.pi / 2, ear) for yaw, ear in self.poses)
        perm = torch.tensor([2, 3, 4, 5, 6, 7, 0, 1])
        rotated_basis = sh_basis(dirs, rotated_poses)
        torch.testing.assert_close(rotated_basis, basis[:, perm], atol=1e-12, rtol=0)

        arm = Readout(self.tiny_model(), "F", self.poses).double()
        x = torch.randn(2, 8, 4, 8, 16, dtype=torch.float64)
        native = arm.spherical.volume(x, basis)
        rotated = arm.spherical.volume(x[:, perm], rotated_basis)
        torch.testing.assert_close(rotated, native, atol=1e-12, rtol=0)

    def test_full_parameter_counts(self):
        counts = {}
        for arm in ARMS:
            source = OAAv2Depth(nviews=8)
            readout = Readout(source, arm, self.poses)
            counts[arm] = count_params(readout)
            if arm == "Ftshuf":
                permutation = readout.spherical.permutation
                self.assertEqual(permutation.shape, (32,))
                torch.testing.assert_close(permutation.sort().values, torch.arange(32))
                self.assertFalse(torch.equal(permutation, torch.arange(32)))
                self.assertIn("spherical.permutation", readout.state_dict())
            if arm == "Fbrand":
                self.assertEqual(readout.spherical.brand.shape, (512, 8, 9))
                self.assertIn("spherical.brand", readout.state_dict())
        self.assertLessEqual(max(counts.values()) / min(counts.values()), 1.02)
        self.assertEqual(counts["F"], counts["Ftshuf"])
        self.assertEqual(counts["F"], counts["Fbrand"])

    def test_shapes_two_steps_and_save_reload(self):
        frozen = FrozenOAA(self.tiny_model(), self.poses)
        batch = {"spec": self.spec, "depth": torch.full((1, 1, 256, 512), 0.27),
                 "mask": torch.ones(1, 1, 256, 512)}
        batch["mask"][..., :16] = 0
        before = {key: value.clone() for key, value in frozen.state_dict().items()}
        for arm in ARMS:
            with self.subTest(arm=arm):
                readout = Readout(self.tiny_model(), arm, self.poses)
                model = DepthModel(frozen, readout).train()
                tracked = readout.head.weight
                optimizer = torch.optim.AdamW(readout.parameters(), lr=5e-4)
                each_step = tracked.detach().clone()
                for _ in range(2):
                    loss = train_step(model, batch, optimizer, list(readout.parameters()),
                                      torch.device("cpu"), "plain", None, 0)
                    self.assertIsNotNone(loss)
                    self.assertTrue(math.isfinite(loss))
                    self.assertFalse(torch.equal(tracked, each_step))
                    each_step = tracked.detach().clone()
                self.assertTrue(all(param.grad is None for param in frozen.parameters()))
                self.assertFalse(frozen.training)

                stream = io.BytesIO()
                torch.save({"state_dict": readout.state_dict(), "args": {"arm": arm}}, stream)
                stream.seek(0)
                saved = torch.load(stream, weights_only=True)
                restored = Readout(self.tiny_model(), saved["args"]["arm"], self.poses)
                restored.load_state_dict(saved["state_dict"], strict=True)
                with torch.no_grad():
                    pred = model.eval()(self.spec)
                    reread = DepthModel(frozen, restored).eval()(self.spec)
                    self.assertEqual(pred.shape, (1, 1, 256, 512))
                    self.assertTrue(((0 <= pred) & (pred <= 1)).all())
                    torch.testing.assert_close(pred, reread, rtol=0, atol=0)
                    if arm == "F":
                        model.shifted = True
                        shifted = model(self.spec)
                        self.assertEqual(shifted.shape, pred.shape)
                        self.assertTrue(torch.isfinite(shifted).all())
                        self.assertFalse(torch.equal(pred, shifted))
        for key, value in frozen.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
