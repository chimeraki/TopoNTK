"""Reusable direct factorizations for compatible right hand sides.

Use correct for a single prediction, for positive damping, or to use iterative
methods when sparse LU would incur substantial fill. These helpers are for
repeated solves such as gradient training on one fixed mask.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from .observable import _matrix, _order, _vector


class _Factor:
    def __init__(self, C, mask, tol):
        n, p = C.shape
        self.tol = tol
        if not 0 < tol < 1:
            raise ValueError("Use a positive tolerance <1")
        r = 1 / np.sqrt(np.maximum(1.0, np.asarray(C.power(2).sum(axis=1)).ravel()))
        R = C.multiply(r[:, None])
        d = np.sqrt(np.asarray(R.power(2).sum(axis=0)).ravel())
        c = np.divide(1.0, d, out=np.ones_like(d), where=d > 0)
        R = R.multiply(c[None, :]).tocsr()
        D = np.where(mask, 0.0, 1.0) * r**2
        self.M = sp.bmat([[sp.diags(D), R], [R.T, sp.csr_matrix((p, p))]], format="csr")
        self.r = r
        self.scale = np.r_[r, c]
        shift = 1.0e-8 * np.r_[np.ones(n), -np.ones(p)]
        self.factor = splu(
            (self.M + sp.diags(shift)).tocsc(), permc_spec="COLAMD", diag_pivot_thresh=0.1
        )

    def solve(self, h):
        rhs = np.zeros(len(self.scale))
        rhs[: len(h)] = self.r * h
        x = self.factor.solve(rhs)
        for it in range(8):
            r = rhs - self.M @ x
            err = np.linalg.norm(r / self.scale)
            if err <= min(1e-11, self.tol) * max(1.0, np.linalg.norm(h)):
                break
            if it < 7:
                x += self.factor.solve(r)
        if not np.isfinite(err) or err > self.tol * max(1.0, np.linalg.norm(h)):
            raise ArithmeticError(f"Residual {err:.3g}. Check consistency, scale and rank.")
        return x[: len(h)] * self.r


class SparseProjector:
    """Repeated application of the orthogonal projector onto range(C)."""

    def __init__(self, C, *, tol=1.0e-8):
        F = _matrix(C)
        self.n = F.shape[0]
        self._solver = _Factor(F, np.zeros(self.n, bool), tol)

    def __call__(self, value):
        v = _vector(value, self.n, "value")
        return v - self._solver.solve(v)


class SparseReadout:
    """Repeated projection and observed-only training loss for one fixed mask.

    Observed vectors must be compatible with range(C). The gradient is
    a representative on the feasible space of observed signals. Its inner
    product with any feasible change gives the directional derivative.
    Query vectors are ordered by increasing edge index.
    """

    def __init__(self, C, observed, *, tol=1.0e-8):
        F = _matrix(C)
        self.n = F.shape[0]
        i, j, mask = _order(observed, self.n)
        self.observed = i.copy()
        self.query = j
        self._solver = _Factor(F, mask, tol)

    def _solve(self, obs, prior):
        y = _vector(obs, len(self.observed), "observed vector")
        g = (
            np.zeros(len(self.query))
            if prior is None
            else _vector(prior, len(self.query), "prior")
        )
        h = np.empty(self.n)
        h[self.observed] = y
        h[self.query] = g
        return g, self._solver.solve(h)

    def predict(self, observed_output, prior=None):
        """Return the minimum-energy lift plus the invisible part of prior."""
        g, v = self._solve(observed_output, prior)
        return g - v[self.query]

    def loss_gradient(self, observed_output, labels):
        """Return the variable part of half the query SSE and a gradient."""
        h = _vector(observed_output, len(self.observed), "observed vector")
        y = _vector(labels, len(self.observed), "labels")
        _, v = self._solve(h - y, None)
        return 0.5 * float(v[self.query] @ v[self.query]), v[self.observed]


def inv_sqrt_moment(x):
    """Apply the analytic ReLU moment inverse square root to a vector."""
    x = np.asarray(x, float)
    if x.ndim != 1 or not len(x):
        raise ValueError("Use a nonempty vector.")
    rho = 1 / (2 * np.pi)
    mean = x.mean()
    return (x - mean) / np.sqrt(1 - rho) + mean / np.sqrt(1 - rho + rho * len(x))
