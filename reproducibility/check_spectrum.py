"""Check the two limiting recurrences in Section 5 and the example in Section 4."""

import numpy as np
from topontk import basis, make_readout, readout, tangent
from itertools import combinations


def verify(C, training, rng):
    U = basis(C)
    J = np.setdiff1d(np.arange(len(C)), training)
    UI = U[training]
    H = UI.T @ UI
    h, R = np.linalg.eigh(H)
    P = tangent(readout(C, flat=True))
    np.testing.assert_allclose(P, U @ U.T, atol=1e-12)
    model = make_readout(C, training)
    a = rng.standard_normal(U.shape[1])
    b = rng.standard_normal(U.shape[1])
    y, f = U @ a, U @ b
    z = rng.standard_normal(len(J))
    value, grad = model.loss_gradient(f[training], y[training])
    pred = model.predict(f[training], z)
    p = model.predict(y[training], z)
    np.testing.assert_allclose(2 * value, (pred - y[J]) @ (pred - y[J]) -
                               (p - y[J]) @ (p - y[J]), atol=1e-11)
    mixed = (h > 1e-10) & (h < 1 - 1e-10)
    for eta in [0.3, 1.0, 1.7]:
        for direction, multiplier in [
            (f[training] - y[training], 1 - eta * h),
            (grad, np.where(mixed, 1 - eta * (1 - h), 1.0)),
        ]:
            after = y - f + eta * (P[:, training] @ direction)
            actual = R.T @ U.T @ after
            predicted = multiplier * (R.T @ (a - b))
            np.testing.assert_allclose(actual, predicted, atol=1e-11)
    return len(h[mixed])


if __name__ == "__main__":
    rng = np.random.default_rng(7361)
    # A tetrahedron has the same signed boundary space with three or four faces.
    pairs = list(combinations(range(4), 2))
    B = np.zeros((6, 4))
    for j, (a, b, c) in enumerate(combinations(range(4), 3)):
        B[[pairs.index(t) for t in [(a, b), (b, c), (a, c)]], j] = [1, 1, -1]
    K = lambda C, normalized: tangent(readout(C, flat=normalized))
    np.testing.assert_allclose(K(B, True), K(B[:, :3], True), atol=1e-12)
    if np.allclose(K(B, False), K(B[:, :3], False)):
        raise AssertionError("Distinct triangle sets should have different raw kernels.")
    # Seven edges of the three adjacent triangles, in the order used in width.py.
    F = np.zeros((7, 3))
    for i in range(3):
        F[[i, i + 1, i + 4], i] = [1, 1, -1]
    splits, mixed = 0, 0
    for design in [B, B[:, :3], F[:, [1]], F[:, :2], F]:
        for C in [design, np.abs(design)]:
            for k in range(1, len(C)):
                for I in combinations(range(len(C)), k):
                    mixed += verify(C, np.array(I), rng)
                    splits += 1
    print("Checked both losses on", splits, "splits and", mixed, "mixed directions.")

