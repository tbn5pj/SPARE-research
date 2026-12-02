from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from spare.calibration import StatePCA, allocate
from spare.config import BACKBONES, Backbone, Projection
from spare.reference import gdn_step, mamba_step, project, scan


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5131)
        self.q, self.k, self.b, self.c = [
            torch.randn(2, 5, 4, 7, dtype=torch.float64) / 3 for _ in range(4)]
        self.x = torch.randn(2, 5, 4, 3, dtype=torch.float64)
        self.beta = torch.rand(2, 5, 4, dtype=torch.float64) * 2
        self.dt = torch.rand_like(self.beta)
        self.a = -torch.rand_like(self.beta)
        self.skip = torch.rand_like(self.beta)
        self.decay = torch.exp(self.a * self.dt)
        self.seed = torch.randn(2, 4, 3, 7, dtype=torch.float64)

    def compare(self, step, vector_inputs, other_inputs, full):
        basis = torch.linalg.qr(torch.randn(4, 7, 7, dtype=torch.float64))[0][..., :7 if full else 3]
        initial = self.seed @ basis
        projected = [project(x, basis) for x in vector_inputs]
        args = ([*projected, *other_inputs] if step is gdn_step else
                [other_inputs[0], *projected, *other_inputs[1:]])
        output, final = scan(step, initial, *args)
        first, interim = scan(step, initial, *(x[:, :2] for x in args))
        second, end = scan(step, interim, *(x[:, 2:] for x in args))
        torch.testing.assert_close(torch.cat([first, second], 1), output, rtol=0, atol=0)
        torch.testing.assert_close(end, final, rtol=0, atol=0)

        # Recompute directly in the native dense coordinate system with an
        # explicit projection operator acting on the inputs.
        projector = basis @ basis.transpose(-1, -2)
        dense_vectors = [project(x, projector) for x in vector_inputs]
        dense_args = ([*dense_vectors, *other_inputs] if step is gdn_step else
                      [other_inputs[0], *dense_vectors, *other_inputs[1:]])
        dense_initial = initial @ basis.transpose(-1, -2)
        dense, dense_final = scan(step, dense_initial, *dense_args)
        torch.testing.assert_close(dense, output, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(dense_final @ basis, final, rtol=1e-12, atol=1e-12)
        if full:
            native_args = ([*vector_inputs, *other_inputs] if step is gdn_step else
                           [other_inputs[0], *vector_inputs, *other_inputs[1:]])
            native, native_final = scan(step, self.seed, *native_args)
            torch.testing.assert_close(native, output, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(native_final @ basis, final, rtol=1e-12, atol=1e-12)

    def test_gdn_packed_math(self):
        for full in (False, True):
            self.compare(gdn_step, (self.q, self.k), (self.x, self.decay, self.beta), full)

    def test_mamba_math(self):
        for full in (False, True):
            self.compare(mamba_step, (self.b, self.c), (self.x, self.dt, self.a, self.skip), full)

    def test_state_pca_and_snapshot_objective(self):
        collector = StatePCA(1, 1, 2)
        collector.observe(0, torch.tensor([[[3., 0.], [0., 0.]]]))
        collector.observe(0, torch.tensor([[[0., 0.], [0., 2.]]]))
        result = collector.finish()
        torch.testing.assert_close(result["eigenvalues"][0, 0], torch.tensor([9., 4.]))
        torch.testing.assert_close(result["bases"][0, 0], torch.eye(2))
        torch.testing.assert_close(result["benefits"][0, 0], torch.tensor([1., 0.]))
        self.assertEqual(result["counts"], [2])

    def test_allocator_ties_and_exact_budget(self):
        scores = torch.tensor([[[.7, .2, .1], [.7, .2, .1], [.5, .4, .1]]])
        self.assertEqual(allocate(scores, 5, minimum=1).tolist(), [[2, 1, 2]])
        self.assertEqual(allocate(scores, 9, minimum=3).tolist(), [[3, 3, 3]])
        with self.assertRaisesRegex(ValueError, "Unreachable"):
            allocate(scores, 10, minimum=1)

    def test_projection_artifact_layout_and_validation(self):
        backbone = Backbone("test", "frozen", 1, 2, 3, 5, 1, 1)
        with patch.dict(BACKBONES, {"test": backbone}), TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            bases = torch.eye(3).expand(1, 2, 3, 3)
            torch.save(dict(model="test", construction="state", bases=bases,
                            ranks=torch.tensor([[1, 2]])), path)
            artifact = Projection.load("test", path, mode="heterogeneous")
            self.assertEqual(artifact.state_bytes("test", batch=3), 3 * 3 * 5 * 4)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                Projection.load("test", path, mode="uniform", expected_sha256="wrong")
            torch.save(dict(model="test", construction="state", bases=bases * 2), path)
            with self.assertRaisesRegex(ValueError, "orthonormal"):
                Projection.load("test", path, mode="uniform")


if __name__ == "__main__":
    unittest.main()
