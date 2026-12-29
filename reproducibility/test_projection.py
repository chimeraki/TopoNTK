"""Run python -m unittest discover -v from the kit root. No downloads."""

import unittest
import numpy as np
import scipy.sparse as sp
from scipy.linalg import null_space
import topontk as t


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(78913)

    def samples(self, reps=20):
        for _ in range(reps):
            n, p = self.rng.integers(3, 19, size=2)
            F = self.rng.integers(-1, 2, size=(n, p)).astype(float)
            F[0] = 0
            F[:, 0] = F[:, 1]
            F[-1] = F[1]
            i = self.rng.permutation(n)[: self.rng.integers(1, n)]
            j = np.setdiff1d(np.arange(n), i)
            g = self.rng.normal(size=len(j))
            w = self.rng.normal(size=p)
            y = F @ w
            yield F, i, j, y, w, g

    def test_recovery_against_nullspace(self):
        for F, i, j, y, w, g in self.samples():
            # Nullspace of the observed orthonormal basis, with absolute scale.
            U = t.basis(F)
            from numpy.linalg import svd

            _, s, V = svd(U[i], full_matrices=True)
            Z = U[j] @ V[(s > 1e-9).sum() :].T
            expected = y[j] + Z @ (Z.T @ (g - y[j]))
            for method in ["svd", "direct", "lsmr", "minres"]:
                ans = t.correct(sp.csr_matrix(F), i, y[i], g, solver=method)
                np.testing.assert_allclose(ans.prediction, expected, atol=2e-6)
                self.assertAlmostEqual(
                    ans.squared_change,
                    np.linalg.norm(g - y[j]) ** 2 - np.linalg.norm(expected - y[j]) ** 2,
                    places=5,
                )
                np.testing.assert_array_equal(ans.query, j)
                self.assertAlmostEqual(ans.estimated_gain, ans.squared_change, places=5)
                low, hi = ans.gain_interval(np.linalg.norm(w))
                self.assertLessEqual(low - 2.0e-5, ans.squared_change)
                self.assertGreaterEqual(hi + 2.0e-5, ans.squared_change)

    def test_dense_sparse_training_scores(self):
        for F, i, j, y, w, g in self.samples():
            dense = t.make_readout(F, i)
            sparse = t.SparseReadout(F, i)
            candidate = F @ self.rng.normal(size=len(w))
            x = self.rng.normal(size=len(w))
            expected = t.correct(F, i, y[i], g).prediction
            p = dense.predict(candidate[i], g)
            np.testing.assert_allclose(p, sparse.predict(candidate[i], g), atol=1.0e-7)
            for model in [dense, sparse]:
                cost, grad = model.loss_gradient(candidate[i], y[i])
                np.testing.assert_allclose(model.predict(y[i], g), expected, atol=1.0e-7)
                self.assertAlmostEqual(
                    2 * cost,
                    np.linalg.norm(y[j] - p) ** 2 - np.linalg.norm(y[j] - expected) ** 2,
                    places=6,
                )
                eps = 1e-5
                dx = F[i] @ x
                numerical = (
                    model.loss_gradient(candidate[i] + eps * dx, y[i])[0]
                    - model.loss_gradient(candidate[i] - eps * dx, y[i])[0]
                ) / (2 * eps)
                self.assertAlmostEqual(numerical, grad @ dx, places=5)
            P = t.SparseProjector(F)
            z = self.rng.normal(size=len(F))
            np.testing.assert_allclose(
                P(z), F @ np.linalg.lstsq(F, z, rcond=None)[0], atol=1e-7
            )
            np.testing.assert_allclose(dense.filter(F)[i], F[i], atol=1e-7)

    def test_closest_safe_proposal(self):
        for F, i, j, y, w, g in self.samples():
            m = t.make_readout(F, i)
            trial = self.rng.normal(size=len(g)) * 50
            p = m.safeguard(g, trial, y[i])
            self.assertTrue(t.audit_change(F, i, y[i], g, p).identifiable)
            np.testing.assert_allclose(m.safeguard(g, p, y[i]), p, atol=1e-7)
            N = null_space(F[i])
            for _ in range(5):
                z = F[j] @ (w + N @ self.rng.normal(size=N.shape[1]) * 10.0)
                self.assertLessEqual(np.linalg.norm(p - z), np.linalg.norm(g - z) + 1e-6)

    def test_approximation_intervals(self):
        for F, i, j, y, w, g in self.samples():
            extra = 0.1 * self.rng.normal(size=len(F))
            truth = y + extra
            eps = np.linalg.norm(extra)
            budget = np.linalg.norm(w)
            prev = -1
            for a in [0.01, 0.1, 0.5, 0.9, 1.0]:
                answer = t.correct(F, i, truth[i], g, damping=a, solver="direct")
                self.assertGreaterEqual(answer.radius + 1.0e-7, prev)
                prev = answer.radius
                exact = t.correct(F, i, truth[i], g, damping=a, solver="svd")
                np.testing.assert_allclose(answer.prediction, exact.prediction, atol=1.0e-7)
                z = truth[j]
                actual = (
                    np.linalg.norm(z - g) ** 2 - np.linalg.norm(z - answer.prediction) ** 2
                )
                self.assertGreaterEqual(actual + 1.0e-6, answer.lower_gain(eps))
                audit = t.audit_change(F, i, truth[i], g, answer.prediction)
                for lo, hi in [
                    answer.gain_interval(budget, deviation=eps),
                    audit.interval(budget, deviation=eps),
                ]:
                    self.assertLessEqual(lo, actual + 1.0e-6)
                    self.assertGreaterEqual(hi, actual - 1.0e-6)
                full = truth.copy()
                full[j] = answer.prediction
                deviation = np.linalg.norm(
                    full - F @ np.linalg.lstsq(F, full, rcond=None)[0]
                )
                self.assertAlmostEqual(deviation, answer.radius, places=6)
            np.testing.assert_array_equal(answer.prediction, g)

    def test_invisible_adversaries(self):
        F, edges = t.from_triangles([(1, 2, 3), (1, 2, 4)])
        i = [0]
        h = [10]
        g = np.full(4, 2.0)
        self.assertEqual(edges[0], (1, 2))
        d = np.array([1.0, -1.0, 1.0, -1.0])
        a = t.audit_change(F, i, h, g, g + d)
        self.assertFalse(a.identifiable)
        self.assertGreater(a.residual, 0.1)
        np.testing.assert_allclose(F[i] @ a.witness, 0.0, atol=1e-8)
        z = F[1:] @ a.witness
        self.assertGreater(z @ d, 0.1)
        self.assertLess((2 * (5 - g - z) @ d - d @ d) * (2 * (5 - g + z) @ d - d @ d), 0.0)
        e = t.correct(F, i, h, g)
        self.assertAlmostEqual(e.squared_change, 36.0)

    def test_zero_pruning(self):
        C, _ = t.from_triangles([(0, 1, 2), (0, 1, 3)])
        y = C @ np.array([0.0, 6.0])
        obs = [1, 0]
        g = np.full(3, 9.0)
        u = t.correct(C, obs, y[obs], g, nonnegative=True)
        self.assertEqual(u.active_columns, 1)
        np.testing.assert_allclose(u.prediction, y[u.query], atol=1e-8)
        with self.assertRaises(ValueError):
            t.correct(-C, obs, y[obs], g, nonnegative=True)

    def test_reorientation_and_column_basis(self):
        for F, i, j, y, w, g in self.samples(6):
            signs = self.rng.choice([-1.0, 1.0], size=len(F))
            Q, _ = np.linalg.qr(self.rng.normal(size=(F.shape[1], F.shape[1])))
            orig = t.correct(F, i, y[i], g)
            flip = t.correct((F @ Q) * signs[:, None], i, y[i] * signs[i], g * signs[j])
            np.testing.assert_allclose(
                flip.prediction, orig.prediction * signs[j], atol=2.0e-7
            )

    def test_degenerate_and_invalid(self):
        for method in ("direct", "minres", "svd"):
            for F in [np.zeros((5, 0)), np.zeros((5, 2))]:
                a = t.correct(F, [0], [0.0], prior=np.ones(4), solver=method)
                self.assertAlmostEqual(a.squared_change, 4.0)
                with self.assertRaises(ArithmeticError):
                    t.correct(F, [0], [1.0], solver=method)
            with self.assertRaises(ArithmeticError):
                t.correct(np.ones((5, 1)), [0, 1], [1, 2], solver=method)
        for bad in [[], [0, 0], [1.2], [-1], [0, 1, 2], [True, False], [10]]:
            with self.assertRaises(ValueError):
                t.correct(np.eye(3), bad, np.ones(len(bad)))
        with self.assertRaises(ValueError):
            t.correct(np.eye(3), [1], [np.nan])
        with self.assertRaises(ValueError):
            t.correct(np.eye(3), [1], [2.0], damping=1.01)
        with self.assertRaises(ValueError):
            t.correct(np.eye(3), [1], [2.0], solver="foo")
        with self.assertRaises(ValueError):
            t.correct(np.eye(3), [1], [2.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            t.make_readout(np.ones((5, 1)), [0, 1]).check([1.0, 2.0])
        with self.assertRaises(ValueError):
            t.from_triangles([(0, 1, 1)])
        C = np.array([[1.0, 0], [1, 1], [0, 1]])
        q = np.array([True, False, False])
        before = C.copy()
        t.correct(C, q, [0.0], nonnegative=True)
        np.testing.assert_array_equal(C, before)


if __name__ == "__main__":
    unittest.main()
