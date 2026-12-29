"""Independent checks of kernels, witnesses, gates and the mask theorem."""

import unittest
import numpy as np
import itertools
import topontk as t


class TangentTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7133)
        self.F, _ = t.from_triangles([(0, 1, 2), (1, 2, 3), (2, 3, 4)], signed=True)
        self.F = self.F.toarray()
        self.V = t.readout(self.F, flat=True)

    def test_explicit_masks_and_projector(self):
        F = self.F
        V = self.V
        U = t.basis(F)
        np.testing.assert_allclose(t.tangent(V), U @ U.T, atol=1e-11)
        for k in range(1, 7):
            for obs in itertools.combinations(range(7), k):
                i = list(obs)
                j = np.setdiff1d(np.arange(7), i)
                diag = t.audit(F, i, U @ U.T)
                self.assertLess(diag.harm, 1e-11)
                self.assertEqual(diag.hidden_only, 3 - np.linalg.matrix_rank(F[i]))
                self.assertEqual(diag.measured_only, 3 - np.linalg.matrix_rank(F[j]))
                W = self.rng.normal(size=(7, 4))
                a = self.rng.normal(size=4)
                K = t.tangent(V, W, a)
                b = t.audit(F, i, K)
                self.assertLessEqual(b.leakage, b.harm + 1e-10)
                self.assertLessEqual(b.harm, b.upper + 1e-10)
                trial = b.witness
                excess = np.sum((trial[j] - K[np.ix_(j, i)] @ trial[i]) ** 2) - np.sum(
                    trial[j] ** 2
                )
                self.assertAlmostEqual(excess, b.harm, places=9)

    def test_step_and_gradient(self):
        V = self.V
        W = self.rng.normal(size=(7, 5))
        a = self.rng.normal(size=5)
        K = t.tangent(V, W, a)
        x = np.r_[W.ravel(), a]

        def fn(x):
            return V @ (np.maximum(0.0, x[:35].reshape(7, 5)) @ x[35:]) / np.sqrt(5)

        eps = 1e-6
        jac = np.stack(
            [(fn(x + eps * u) - fn(x - eps * u)) / (2 * eps) for u in np.eye(len(x))],
            axis=1,
        )
        np.testing.assert_allclose(jac @ jac.T, K, atol=1e-8)
        # Large changes deliberately exercise gate crossings.
        g = 10 * self.rng.normal(size=7)
        move = t.network_step(V, W, a, g)
        np.testing.assert_allclose(move, fn(x + jac.T @ g) - fn(x), atol=1e-7)
        self.assertTrue(np.any((x[:35] > 0) != ((x + jac.T @ g)[:35] > 0)))

    def test_two_disjoint_triangles(self):
        F, edges = t.from_triangles([(0, 1, 2), (3, 4, 5)])
        K = t.tangent(t.readout(F))
        rho = 1 / (2 * np.pi)
        eta = 1 / (9 * (1 + 2 * rho))
        r = F.toarray()[:, 0]
        pred = eta * K @ r
        np.testing.assert_allclose(pred[:3], 1.0)
        np.testing.assert_allclose(pred[3:], 3 * rho / (1 + 2 * rho))
        self.assertLess(eta * np.linalg.norm(K, 2), 2.0)
        self.assertGreater(t.audit(F, [0, 1, 2], eta * K).harm, 0.0)

    def test_filtering(self):
        V = self.V
        I = np.flatnonzero(self.F[:, 0])
        read = t.make_readout(self.F, I)
        self.assertEqual((read.measured_only, read.hidden_only, read.mixed), (1, 1, 1))
        B = read.filter(V)
        np.testing.assert_allclose(B[I], V[I], atol=1e-10)
        np.testing.assert_allclose(
            t.tangent(B), read.visible @ read.visible.T, atol=1.0e-10
        )
        Y = read.filter(V, mixed_only=True)
        self.assertEqual(np.linalg.matrix_rank(Y, tol=1.0e-9), 1)
        z = self.rng.normal(size=len(self.F))
        K = t.tangent(np.eye(len(z)))
        np.testing.assert_allclose(t.inv_sqrt_moment(K @ t.inv_sqrt_moment(z)), z)
        W = self.rng.normal(size=(7, 8))
        a = self.rng.normal(size=8)
        grad = np.zeros(7)
        grad[I] = self.rng.normal(size=len(I))
        np.testing.assert_allclose(
            t.network_step(B, W, a, grad)[I], t.network_step(V, W, a, grad)[I], atol=1e-10
        )

    def test_dead_and_raw(self):
        V = self.V
        W = -np.ones((7, 3))
        a = np.ones(3)
        np.testing.assert_allclose(t.tangent(V, W, a), 0.0)
        np.testing.assert_allclose(t.network_step(V, W, a, np.ones(7)), 0.0)
        K = t.tangent(t.readout(self.F))
        self.assertGreater(
            max(t.audit(self.F, [i], K / np.linalg.norm(K, 2)).harm for i in range(7)), 1e-4
        )

    def test_zero_rows_and_invalid_inputs(self):
        F, _ = t.from_triangles([(0, 1, 2)], extra_edges=[(2, 3)])
        V = t.readout(F, flat=True)
        self.assertEqual(t.audit(F, [3], t.tangent(V)).harm, 0.0)
        with self.assertRaises(ValueError):
            t.audit(F, [1], np.eye(4))
        with self.assertRaises(ValueError):
            t.audit(F, [1], -t.tangent(V))


if __name__ == "__main__":
    unittest.main()
