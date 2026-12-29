"""Readouts, scores and gradients that only use the observed labels."""

from dataclasses import dataclass
import numpy as np
from .tangent import basis
from .observable import _vector, _order


@dataclass(frozen=True)
class Readout:
    """A small-operator factorization for repeated training or selection.

    Use make_readout instead of constructing this dataclass directly.
    Observations follow the order supplied to make_readout. Query predictions
    and priors follow the increasing edge indices in query. Candidates may
    be arbitrary. Only for candidates in range(C) does lifting preserve
    their observations exactly.
    """

    observed: np.ndarray
    query: np.ndarray
    visible: np.ndarray
    invisible: np.ndarray
    left: np.ndarray
    singular: np.ndarray
    tol: float

    @property
    def measured_only(self):
        return int(np.count_nonzero(self.singular >= 1 - self.tol))

    @property
    def hidden_only(self):
        return self.invisible.shape[1]

    @property
    def mixed(self):
        return self.visible.shape[1] - self.measured_only

    def check(self, labels):
        """Reject inconsistent observations. Passing is not evidence about future data."""
        y = _vector(labels, len(self.observed), "labels")
        r = y - self.left @ (self.left.T @ y)
        if np.linalg.norm(r) > self.tol * max(1.0, np.linalg.norm(y)):
            raise ValueError(
                "Observed labels are incompatible with the proposed signal space."
            )
        return y

    def lift(self, observed_output):
        """Minimum signal-norm lift after projecting to feasible observations."""
        y = _vector(observed_output, len(self.observed), "observed_output")
        return self.visible @ ((self.left.T @ y) / self.singular)

    def retain(self, prior=None):
        """The component of a prior unsupported by the observations."""
        if prior is None:
            return np.zeros(len(self.query))
        g = _vector(prior, len(self.query), "prior")
        N = self.invisible[self.query]
        return N @ (N.T @ g)

    def predict(self, observed_output, prior=None):
        """Deploy a learner using the same hidden component for all candidates."""
        return self.lift(observed_output)[self.query] + self.retain(prior)

    def optimum(self, labels, prior=None):
        """Projection of the query prior onto the set of feasible completions."""
        return self.predict(self.check(labels), prior)

    def filter(self, V, *, mixed_only=False):
        """Remove hidden-only modes of a branch whose columns belong to range(C).

        If mixed_only=True, also remove measured-only modes. To preserve
        their training fit, supply a separate branch using measured labels.
        """
        V = np.asarray(V, float)
        if V.ndim != 2 or len(V) != len(self.visible) or not np.isfinite(V).all():
            raise ValueError("Expected a finite matrix of edge signals.")
        B = self.visible
        if mixed_only:
            B = B[:, self.singular < 1 - self.tol]
        return B @ (B.T @ V)

    def loss_gradient(self, observed_output, labels):
        """Half the variable part of query SSE, and its gradient w.r.t. model outputs.

        Only the deployed predictor from predict, with a fixed prior, has
        true half-SSE equal to this value plus a common unknown constant,
        and this requires the target to be in the proposed space.
        """
        r = _vector(observed_output, len(self.observed), "observed_output") - self.check(
            labels
        )
        z = self.left.T @ r
        w = np.maximum(0.0, 1 / self.singular**2 - 1.0)
        return float(0.5 * z @ (w * z)), self.left @ (w * z)

    def safeguard(self, prior, proposal, labels):
        """Closest prediction to a proposal that cannot hurt the prior on any completion."""
        g = _vector(prior, len(self.query), "prior")
        f = _vector(proposal, len(self.query), "proposal")
        p = self.optimum(labels, g)
        s = f - p - self.retain(f - p)
        length = np.linalg.norm(s)
        if length == 0:
            return p
        return p + min(1.0, np.linalg.norm(p - g) / length) * s


def make_readout(C, observed, *, tol=1.0e-9):
    """Factor a small signal space once. tolerances refer to singular values."""
    if not 0 < tol < 0.5:
        raise ValueError("Use a positive tolerance < 0.5")
    U = basis(C)
    i, j, _ = _order(observed, len(U))
    A = U[i]
    # Only request a complete right basis if A has fewer rows than columns.
    L, s, Vt = np.linalg.svd(A, full_matrices=A.shape[0] < A.shape[1])
    rank = int(np.count_nonzero(s > tol))
    V = U @ Vt.T
    return Readout(i.copy(), j, V[:, :rank], V[:, rank:], L[:, :rank], s[:rank], tol)
