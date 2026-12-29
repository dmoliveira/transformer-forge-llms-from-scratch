import unittest

import torch

from gpt.table_moment import BETA, TILE_ROWS, TableMoment


def collect(state):
    return torch.cat([x for _, x in state.tiles()])


class TokenTableMoment(unittest.TestCase):
    def test_shape_guards(self):
        for value in (
            torch.zeros(3),
            torch.zeros(0, 4),
            torch.zeros(3, 4, dtype=torch.float64),
        ):
            with self.assertRaises(ValueError):
                TableMoment(value, True)
        with self.assertRaises(ValueError):
            TableMoment(torch.zeros(2, 3), True).update(torch.ones(3, 2))

    def test_zero_and_separable(self):
        p = torch.zeros(TILE_ROWS + 5, 3)
        m = TableMoment(p, True)
        m.update(p)
        self.assertTrue(torch.equal(collect(m), p))
        g = torch.arange(len(p), dtype=torch.float32)[:, None] * torch.tensor(
            [0.0, -0.25, 0.5]
        )
        m.update(g)
        self.assertEqual([len(x) for _, x in m.tiles()], [TILE_ROWS, 5])
        self.assertEqual(m.nbytes(), (len(p) + 3) * 4)
        torch.testing.assert_close(collect(m), g.square() * (1 - BETA))
        m.step(p, g, 0.0001, (1.0 - BETA) ** 0.5)
        self.assertTrue(torch.isfinite(p).all())
        self.assertTrue(torch.equal(p[:, 0], torch.zeros(len(p))))
        self.assertLess(p[-1, 2].item(), 0)

    def test_correlated_update_and_marginals(self):
        p = torch.eye(3)
        d = TableMoment(p, False)
        f = TableMoment(p, True)
        for grad in [p, p * 2]:
            for state in [d, f]:
                state.update(grad)
        self.assertFalse(torch.equal(collect(d), collect(f)))
        actual = collect(f)
        torch.testing.assert_close(
            actual, torch.full_like(p, (BETA + 4) * (1 - BETA) / 3)
        )
        for dim in [0, 1]:
            torch.testing.assert_close(actual.mean(dim), collect(d).mean(dim))

    def test_tiled_dense_agrees_bitwise_with_aligned_expression(self):
        gen = torch.Generator().manual_seed(851)
        grad = torch.randn(2 * TILE_ROWS + 3, 13, generator=gen)
        p = torch.randn(grad.shape, generator=gen)
        expected = p.clone()
        m = TableMoment(p, False)
        first = torch.zeros_like(p)
        second = torch.zeros_like(p)
        for i in range(1, 4):
            g = grad * i
            m.update(g)
            second.mul_(BETA).add_(g.square() * (1.0 - BETA))
            first.lerp_(g, 1.0 - 0.9)
            correction = (1.0 - BETA**i) ** 0.5
            scale = 0.0002 / (1.0 - 0.9**i)
            m.step(p, first, scale, correction)
            expected.sub_((first / (second.sqrt() / correction + 1e-8)) * scale)
            self.assertTrue(torch.equal(p, expected))

    def test_count_tied_state_once(self):
        p = torch.empty(40478, 64)
        self.assertEqual(
            TableMoment(p, False).nbytes() - TableMoment(p, True).nbytes(), 10_200_200
        )
