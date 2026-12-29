import math
import unittest

import torch

from gpt.table_projection import ProjectedTable, right_basis


class ProjectionTests(unittest.TestCase):
    def test_fixed_direction_nontrivial_update_and_partial_tile(self):
        param = torch.zeros(1029, 2)
        g = torch.tensor([3.0, 4.0]).repeat(len(param), 1)
        basis = torch.tensor([[0.6], [0.8]])
        opt = ProjectedTable(param, 1, 16)
        opt.step(param, g, 0.01, math.sqrt(0.001), shared_basis=basis)
        self.assertTrue(
            torch.allclose(param, -basis.T.expand_as(param) * 0.001, atol=1e-9)
        )
        self.assertEqual(opt.sizes(), (4116, 4116, 8))
        self.assertTrue(opt.metrics["refresh"])
        self.assertEqual(opt.metrics["decomposition_ms"], 0)
        # Shared-basis replay owns the basis, independent of the original tensor.
        basis.zero_()
        self.assertAlmostEqual(opt.basis.square().sum().item(), 1)
        with self.assertRaises(ValueError):
            opt.step(param, g, 0.01, 1, shared_basis=basis)

    def test_identity_matches_dense_across_updates(self):
        p = torch.zeros(11, 4)
        target = p.clone()
        m, v = p.clone(), p.clone()
        opt = ProjectedTable(p, 4, 2)
        source = torch.Generator().manual_seed(18)
        for i in range(1, 8):
            g = torch.randn(p.shape, generator=source)
            scale = 0.0005 / (1 - 0.9**i)
            corr = math.sqrt(1 - 0.999**i)
            m.lerp_(g, 1.0 - 0.9)
            v.mul_(0.999).add_(g.square() * (1.0 - 0.999))
            target.sub_(m / (v.sqrt() / corr + 1e-8) * scale)
            opt.step(p, g, scale, corr, shared_basis=torch.eye(4) if i % 2 else None)
            self.assertTrue(torch.equal(p, target))
            self.assertEqual(opt.metrics["refresh"], bool(i % 2))

    def test_known_spectrum_orthogonal_and_sign(self):
        a = torch.diag(torch.tensor([-4.0, 1.0, -3.0, -2.0]))
        basis, energy = right_basis(a, 2)
        self.assertAlmostEqual(energy, 25 / 30)
        self.assertTrue(torch.equal(basis, torch.eye(4)[:, [0, 2]]))
        self.assertEqual(basis.untyped_storage().nbytes(), 2 * 4 * 4)
        self.assertTrue(torch.equal(basis.T @ basis, torch.eye(2)))

    def test_zero_and_real_refresh_cadence(self):
        p = torch.zeros(10, 9)
        opt = ProjectedTable(p)
        refresh = []
        for step in range(1, 49):
            opt.step(p, torch.zeros_like(p), 0.001, 1.0)
            if opt.metrics["refresh"]:
                refresh.append(step)
                self.assertIsNone(opt.metrics["captured"])
            self.assertEqual(opt.sizes(), (320, 320, 288))
        self.assertEqual(refresh, [1, 17, 33])
        self.assertEqual(p.abs().max().item(), 0.0)

    def test_wrong_shape_or_basis_is_rejected(self):
        for p in [
            torch.ones(8, 3),
            torch.ones(8),
            torch.ones(2, 9),
            torch.ones(9, 8, dtype=torch.float64),
        ]:
            with self.assertRaises(ValueError):
                ProjectedTable(p)
        x = torch.zeros(16, 8)
        with self.assertRaises(ValueError):
            ProjectedTable(x).step(x, x, 0.1, 1.0, shared_basis=torch.ones(8, 8))
