"""First-step prediction diagnostics with observed labels only."""
import numpy as np
from .observable import _matrix, _order, _vector
from .sparse import SparseProjector


def first_gain(C, observed, labels, *, step=1.0):
    """Held-out SSE reduction from zero for the normalized limiting kernel.

    This requires the full signal to be in range(C). The function cannot
    verify this hypothesis from the observations. The observed label order
    matches the input indices. Near-zero results require a numerical tolerance.
    """
    F = _matrix(C)
    i, _, _ = _order(observed, F.shape[0])
    if not 0 < step < 2:
        raise ValueError("step must lie strictly between zero and two")
    s = np.zeros(F.shape[0])
    s[i] = _vector(labels, len(i), "labels")
    d = s - SparseProjector(F)(s) if F.nnz else s
    return float(step*(2-step)*(d @ d) + step**2*(d[i] @ d[i]))

