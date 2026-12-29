"""Dense reference computations for small complexes.

The public correction solver in observable.py works with sparse C and never
requires these dense objects. All weights have variance one. No factors of
two or normalizations of the label loss are implicit.
"""

from dataclasses import dataclass
import numpy as np
from .observable import _matrix, _order


def _small(C):
    A = _matrix(C)
    if max(A.shape) > 5000:
        raise ValueError(
            "Dense diagnostics are for small operators. Use correct for sparse data."
        )
    return A.toarray()


def basis(C, rtol=None):
    """Orthonormal basis of the edge signal space by numerical rank."""
    F = _small(C)
    U, s, _ = np.linalg.svd(F, full_matrices=False)
    tol = max(F.shape) * np.finfo(float).eps if rtol is None else float(rtol)
    if tol < 0 or not np.isfinite(tol):
        raise ValueError("invalid relative tolerance")
    return U[:, s > tol * s.max(initial=0.0)]


def relu_moment(n):
    """Infinite-width two-layer ReLU NTK on n identity inputs."""
    rho = 1 / (2 * np.pi)
    return (1 - rho) * np.eye(n) + rho * np.ones((n, n))


def readout(C, *, flat=False):
    """Return V in V @ ReLU(W) @ a / sqrt(m), for W of shape (n,m).

    Raw V = C C.T. If flat is true, normalize the infinite-width tangent
    kernel to the orthogonal projector on range(C).
    """
    F = _small(C)
    V = F @ F.T
    if not flat:
        return V
    U = basis(F)
    L = U.T @ V
    v, Z = np.linalg.eigh(L @ relu_moment(len(F)) @ L.T)
    if np.any(v <= 0):
        raise ArithmeticError("The analytic kernel is too ill-conditioned to normalize.")
    return (U @ Z / np.sqrt(v)) @ (Z.T @ L)


def tangent(V, W=None, a=None):
    """Infinite kernel if W and a omitted. Otherwise the empirical NTK.

    Both layers are trained. ReLU derivative at zero is set to zero.
    """
    V = np.asarray(V, float)
    if V.ndim != 2 or not np.isfinite(V).all():
        raise ValueError("Expected a finite readout matrix")
    if W is None and a is None:
        return V @ relu_moment(V.shape[1]) @ V.T
    W = np.asarray(W, float)
    a = np.asarray(a, float)
    if (
        a.ndim != 1
        or not a.size
        or W.shape != (V.shape[1], len(a))
        or not np.isfinite(W).all()
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected finite W of shape (n,m) and a of shape (m,).")
    H = np.maximum(W, 0)
    G = H @ H.T + np.diag((W > 0) @ (a**2))
    return (V @ G @ V.T) / len(a)


def network_step(V, W, a, gradient, step=1.0):
    """Exact change after one parameter update with negative output gradient.

    gradient is the observed residual padded with zeros, in edge space.
    All parameters are updated simultaneously. Inputs remain unchanged.
    """
    V, W, a, gradient = map(lambda z: np.asarray(z, dtype=float), (V, W, a, gradient))
    z = V.T @ gradient
    s = step / np.sqrt(len(a))
    R = np.maximum(0, W)
    b = a + s * (R.T @ z)
    W1 = W + s * (W > 0) * np.outer(z, a)
    return V @ (np.maximum(0, W1) @ b - R @ a) / np.sqrt(len(a))


@dataclass(frozen=True)
class Audit:
    """Worst query SSE increase over the unit ball of feasible residuals."""

    harm: float
    witness: np.ndarray
    measured_only: int
    hidden_only: int
    mixed: int
    leakage: float
    upper: float


def audit(C, observed, K, *, step=1.0, tol=1.0e-9):
    """Audit the first tangent step and return a maximizing residual.

    step lies in (0,2) as the reference kernel is normalized to the projector.
    Only use the classification of endpoint dimensions if the eigenvalues
    near 0 and 1 are well separated from the interior at the given tolerance.
    """
    U = basis(C)
    n, r = U.shape
    i, j, _ = _order(observed, n)
    K = np.asarray(K, dtype=float)
    if (
        K.shape != (n, n)
        or not np.isfinite(K).all()
        or not 0 < step < 2
        or not 0 < tol < 0.5
    ):
        raise ValueError("Invalid kernel, step or tolerance")
    B = U.T @ K @ U
    scale = max(np.linalg.norm(K), 1.0)
    if (
        np.linalg.norm(K - K.T) > tol * scale
        or np.linalg.norm(K - U @ B @ U.T) > tol * scale
    ):
        raise ValueError("Kernel must be symmetric with range contained in range(C)")
    if np.linalg.eigvalsh(B).min(initial=0) < -tol * scale:
        raise ValueError("Kernel must be positive semidefinite")
    if not r:
        return Audit(0.0, np.zeros(n), 0, 0, 0, 0.0, 0.0)
    h, R = np.linalg.eigh(U[i].T @ U[i])
    m0, m1 = h <= tol, h >= 1 - tol
    mix = ~(m0 | m1)
    E = R.T @ (B - np.eye(r)) @ R
    H = U[i].T @ U[i]
    residual = np.eye(r) - step * B @ H
    G = U[j].T @ U[j]
    D = residual.T @ G @ residual - G
    d, Z = np.linalg.eigh((D + D.T) * 0.5)
    w = U @ Z[:, -1] if d[-1] > 0 else np.zeros(n)
    cross = np.linalg.norm(E[m0][:, m1], 2) if m0.any() and m1.any() else 0.0
    gap = (step * h[mix] * (1 - h[mix]) * (2 - step * h[mix])).min(initial=np.inf)
    upper = step * cross + (step**2 + 9 * step**2 / gap) * np.linalg.norm(E, 2) ** 2
    return Audit(
        float(max(0.0, d[-1])),
        w,
        int(m1.sum()),
        int(m0.sum()),
        int(mix.sum()),
        float(step * cross),
        float(upper),
    )
