"""Observable improvements for graph predictions on a known edge set.

Rows are edges. Columns of C span allowed signals, e.g. signed boundaries,
unsigned incidence columns or a fixed tangent feature map. The gain returned
by the exact procedure is a structural statement, not a statistical forecast.
"""

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import minres, splu, lsmr


def _matrix(C):
    if np.iscomplexobj(C):
        raise ValueError("Use a real matrix.")
    a = sp.csr_matrix(C, dtype=float, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    if a.ndim != 2 or a.shape[0] < 2 or not np.isfinite(a.data).all():
        raise ValueError("Use a finite edge-by-feature matrix with at least two rows.")
    return a


def _order(observed, n):
    ii = np.asarray(observed)
    if ii.ndim != 1:
        raise ValueError("observed must be an index list or a boolean mask")
    if ii.dtype.kind == "b":
        if len(ii) != n:
            raise ValueError("wrong mask length")
        ii = np.flatnonzero(ii)
    if (
        ii.dtype.kind not in "iu"
        or not 0 < len(ii) < n
        or ii.min() < 0
        or ii.max() >= n
        or len(np.unique(ii)) != len(ii)
    ):
        raise ValueError("Supply a nonempty proper subset of distinct edge indices.")
    mask = np.zeros(n, dtype=bool)
    mask[ii] = True
    return ii, np.flatnonzero(~mask), mask


def _vector(v, n, name):
    if np.iscomplexobj(v):
        raise ValueError(f"{name} must be real")
    z = np.asarray(v, dtype=float)
    if z.shape != (n,) or not np.isfinite(z).all():
        raise ValueError(f"{name} must contain exactly {n} finite values")
    return z


@dataclass(frozen=True)
class Update:
    """A query prediction and its mathematical and numerical diagnostics.

    query gives increasing edge indices, independent of input label order.
    squared_change is a *sum* over query edges. For an exact projection and
    compatible full target this equals the gain in squared error, to solver
    accuracy. For a damped solve use lower_gain with a justified error bound.
    """

    query: np.ndarray
    prediction: np.ndarray
    change: np.ndarray
    squared_change: float
    radius: float
    dual_norm: float
    primal_residual: float
    dual_residual: float
    active_columns: int
    solver: str
    iterations: int
    estimated_gain: float
    scaled_residual: float

    def gain_interval(self, budget, *, deviation=0.0):
        """Bound realized SSE improvement given two external norm bounds.

        For the working operator F assume y=F w+e with Euclidean norms
        ||w||<=budget and ||e||<=deviation. This identity accounts for a
        nonzero dual residual without requiring the primal system to be
        solved exactly. It does not enclose floating-point rounding error.
        """
        if (
            not np.isfinite(deviation)
            or deviation < 0
            or not np.isfinite(budget)
            or budget < 0
        ):
            raise ValueError("Supply finite nonnegative norm bounds.")
        half = 2 * (self.scaled_residual * budget + self.dual_norm * deviation)
        return self.estimated_gain - half, self.estimated_gain + half

    def lower_gain(self, deviation):
        """Lower bound at a supplied bound on distance to the signal span.

        As in the paper, this relation is exact-arithmetic. A small numerical
        residual is a diagnostic, not a verified floating-point certificate.
        With zero pruning it refers to the *reduced* span.
        """
        if not np.isfinite(deviation) or deviation < 0:
            raise ValueError("deviation must be a finite nonnegative norm")
        return self.squared_change + 2 * self.dual_norm * (self.radius - deviation)

    @property
    def break_even_radius(self):
        if self.dual_norm == 0:
            return np.inf
        return self.radius + self.squared_change / (2 * self.dual_norm)


def _dense(F, mask, h, a):
    # Small independent SVD reference. For a>0 solve weighted least squares.
    C = F.toarray()
    obs, query = C[mask], C[~mask]
    if a > 0:
        r = np.where(mask, 1.0, np.sqrt(a))
        w = np.linalg.lstsq(C * r[:, None], h * r, rcond=None)[0]
        v = (h - C @ w) / np.where(mask, a, 1.0)
    else:
        U, s, V = np.linalg.svd(obs, full_matrices=True)
        tol = np.finfo(float).eps * max(obs.shape) * s.max(initial=0.0)
        rank = int((s > tol).sum())
        w = V[:rank].T @ ((U[:, :rank].T @ h[mask]) / s[:rank])
        Z = V[rank:].T
        if Z.shape[1]:
            # Use a tolerance relative to the original scale if BZ vanishes.
            D = query @ Z
            p, t, q = np.linalg.svd(D, full_matrices=False)
            r = int(
                (
                    t
                    > max(
                        tol,
                        np.finfo(float).eps * max(C.shape) * np.linalg.norm(C, ord="fro"),
                    )
                ).sum()
            )
            w += Z @ (q[:r].T @ ((p[:, :r].T @ (h[~mask] - query @ w)) / t[:r]))
        v = h - C @ w
        v[mask] = np.linalg.lstsq(obs.T, -query.T @ v[~mask], rcond=None)[0]
    return v, w, 1


def _system(F, mask, h, a, solver, tol, limit):
    """Solve [D C; C^T 0] [v;w]=[h;0]. Scaling preserves the solution set."""
    n, p = F.shape
    if solver == "svd":
        return _dense(F, mask, h, a)
    r = 1 / np.sqrt(np.maximum(1.0, np.asarray(F.power(2).sum(axis=1)).ravel()))
    R = F.multiply(r[:, None])
    col = np.sqrt(np.asarray(R.power(2).sum(axis=0)).ravel())
    c = np.divide(1.0, col, out=np.ones_like(col), where=col > 0)
    R = R.multiply(c[None, :]).tocsr()
    D = np.where(mask, a, 1.0) * r * r
    K = sp.bmat([[sp.diags(D), R], [R.T, None]], format="csr")
    target = np.r_[r * h, np.zeros(p)]
    it = 0
    if solver == "direct":
        # The auxiliary primal/dual regularizer only creates an invertible
        # preconditioner. Refine on the original, possibly singular equations.
        shift = 1.0e-8 * np.r_[np.ones(n), -np.ones(p)]
        factor = splu(
            (K + sp.diags(shift)).tocsc(), permc_spec="COLAMD", diag_pivot_thresh=0.1
        )
        x = factor.solve(target)
        for it in range(1, 9):
            e = target - K @ x
            if np.linalg.norm(e) <= min(tol * 1e-3, 2e-12) * max(np.linalg.norm(h), 1.0):
                break
            x += factor.solve(e)
    elif solver == "minres":

        def count(_):
            nonlocal it
            it += 1

        x, status = minres(
            K, target, rtol=min(1.0e-14, tol * 1.0e-6), maxiter=limit, callback=count
        )
        if status < 0:
            raise ArithmeticError("Krylov solve failed.")
    elif solver == "lsmr":
        x, _, it = lsmr(K, target, atol=tol * 1e-4, btol=tol * 1e-4, maxiter=limit)[:3]
    else:
        raise ValueError("Unknown solver")
    return x[:n] * r, x[n:] * c, it


def correct(
    C,
    observed,
    labels,
    prior=None,
    *,
    damping=0.0,
    nonnegative=False,
    solver="auto",
    tol=1e-7,
    maxiter=30000,
):
    """Correct a fixed predictor from labels on a subset of edges.

    C is a dense or sparse edge-by-group operator. Supply labels only for
    observed indices, in their given order. prior contains predictions on
    the *remaining* rows in increasing index order, defaulting to zero.
    A value of damping=0 requires compatible observed labels and projects
    prior to the closest feasible query prediction. For 0<damping<=1 solve
    the relaxed problem. At 1 the prior is unchanged.

    nonnegative=True additionally assumes C >= 0 and nonnegative latent
    group weights. It removes groups touching observed zeros. It does not
    silently project all coefficients to the positive orthant.
    """
    F = _matrix(C)
    n = F.shape[0]
    i, j, mask = _order(observed, n)
    y = _vector(labels, len(i), "labels")
    g = np.zeros(len(j)) if prior is None else _vector(prior, len(j), "prior")
    a = float(damping)
    if not 0 <= a <= 1 or not 0 < tol < 1 or maxiter < 1:
        raise ValueError(
            "Use damping in [0,1], a positive tolerance and an iteration limit."
        )
    if nonnegative:
        if (F.data < 0).any() or (y < 0).any():
            raise ValueError(
                "Zero pruning requires nonnegative incidence and observations."
            )
        F = F[:, np.asarray(F[i[y == 0]].sum(axis=0)).ravel() == 0]
    h = np.empty(n)
    h[i], h[j] = y, g
    if solver not in {"auto", "svd", "direct", "lsmr", "minres"}:
        raise ValueError("Unknown solver")
    if solver == "auto":
        if max(F.shape) <= 300:
            solver = "svd"
        elif (
            max(F.shape) > 7000
            and F.shape[1] > 6000
            and np.count_nonzero(np.diff(F.indptr) >= 3) > 0.07 * n
        ):
            solver = "minres"
        else:
            solver = "direct"
    if not F.nnz:
        v = h.copy()
        if a == 0:
            v[mask] = 0.0
        else:
            v[mask] /= a
        w, it = np.zeros(F.shape[1]), 0
    else:
        v, w, it = _system(F, mask, h, a, solver, tol, maxiter)
    vp = np.linalg.norm(F @ w + np.where(mask, a, 1.0) * v - h)
    vd = np.linalg.norm(F.T @ v)
    if not np.isfinite(vp + vd) or max(vp, vd) > tol * max(1.0, np.linalg.norm(h)):
        raise ArithmeticError(
            f"Linear solve failed its residual check ({vp:.2g}, {vd:.2g}). "
            "Check the signal assumption, use positive damping for incompatible labels, "
            "or try a different solver."
        )
    d = -(1 - a) * v[j]
    estimate = float(2 * (1 - a) * (v @ h) - d @ d)
    return Update(
        j,
        g + d,
        d,
        float(d @ d),
        float(a * np.linalg.norm(v)),
        float((1 - a) * np.linalg.norm(v)),
        float(vp),
        float(vd),
        F.shape[1],
        solver,
        it,
        estimate,
        float((1 - a) * vd),
    )
