"""Audit a particular change without accessing the query labels."""

from dataclasses import dataclass
import numpy as np
from scipy.sparse.linalg import lsmr
from .observable import _matrix, _order, _vector


@dataclass(frozen=True)
class GainAudit:
    """A gain estimate and an identifiability test to numerical tolerance.

    If identifiable is False, the estimate alone is meaningless without
    bounds on latent coefficients. With a correct structural model,
    C @ witness is a signal zero on all observations, whose query inner
    product with the proposed change is nonzero (up to solver tolerance).
    """

    identifiable: bool
    estimate: float
    residual: float
    witness: np.ndarray
    dual_norm: float
    observed_misfit: float

    def interval(self, budget, *, deviation=0.0):
        """Gain range if y=Cw+e, ||w||<=budget and ||e||<=deviation."""
        if (
            not np.isfinite(budget)
            or budget < 0
            or not np.isfinite(deviation)
            or deviation < 0
        ):
            raise ValueError("Supply nonnegative finite norm bounds.")
        if deviation < self.observed_misfit - 1.0e-7 * max(1.0, self.observed_misfit):
            raise ValueError("The observed labels contradict the proposed error bound.")
        margin = 2 * (self.residual * budget + self.dual_norm * deviation)
        return self.estimate - margin, self.estimate + margin


def audit_change(C, observed, labels, prior, proposal, *, tol=1e-7, maxiter=30000):
    """Check if the change in query SSE follows from available measurements.

    This check assumes unrestricted real coefficients. An inconclusive result
    can become conclusive if additional restrictions such as signs are known.
    Invalid observed labels make the exact premise infeasible. In that case
    use interval with justified bounds and a nonzero deviation.
    """
    if not 0 < tol < 1 or maxiter < 1:
        raise ValueError("Invalid tolerance or iteration limit")
    F = _matrix(C)
    i, j, _ = _order(observed, F.shape[0])
    h = _vector(labels, len(i), "labels")
    g = _vector(prior, len(j), "prior")
    d = _vector(proposal, len(j), "proposal") - g
    A = F[i]
    B = F[j]
    rhs = B.T @ d

    def solve(M, y):
        if not M.nnz:
            return np.zeros(M.shape[1])
        ans = lsmr(
            M,
            y,
            atol=min(1.0e-11, tol * 1.0e-4),
            btol=min(1.0e-11, tol * 1.0e-4),
            maxiter=maxiter,
        )
        if ans[1] not in [0, 1, 2, 4, 5]:
            raise ArithmeticError("Least squares did not converge.")
        return ans[0]

    a = solve(A.T, rhs)
    unfit = float(np.linalg.norm(A @ solve(A, h) - h))
    witness = rhs - A.T @ a
    r = float(np.linalg.norm(witness))
    estimable = r <= tol * max(1.0, np.linalg.norm(rhs))
    if not estimable:
        if np.linalg.norm(A @ witness) > tol * max(1.0, np.linalg.norm(A.data) * r):
            raise ArithmeticError("The computed witness failed to satisfy the mask.")
    score = float(2 * (a @ h - g @ d) - d @ d)
    return GainAudit(
        bool(estimable and unfit <= tol * max(1.0, np.linalg.norm(h))),
        score,
        r,
        witness,
        float(np.hypot(np.linalg.norm(a), np.linalg.norm(d))),
        unfit,
    )
