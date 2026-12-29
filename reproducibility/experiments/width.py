"""Finite vs infinite width test for exact and nonlinear gradient steps."""

import argparse, sys, csv
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from topontk.tangent import readout, tangent, audit, network_step, basis


def strip(k):
    # Faces (j,j+1,j+2), edges oriented with increasing vertex index.
    # Consecutive edges (0,1),...,(k,k+1) then chords (0,2),...,(k-1,k+1).
    F = np.zeros((2 * k + 1, k))
    for j in range(k):
        F[[j, j + 1, j + k + 1], j] = [1, 1, -1]
    return F


def designs():
    # Three masks on one complex, and a shorter strip as a geometric control.
    for k in [2, 3]:
        F = strip(k)
        masks = {"single": [0], "interior": list(range(k + 1, 2 * k + 1))}
        if k == 3:
            masks["separated"] = [0, 1, k + 1]
        yield F, masks


def run(F, masks, reps, widths, seed):
    n, k = F.shape
    eta = 1.0
    A = readout(F, flat=True)
    U = basis(F)
    P = U @ U.T
    assert np.allclose(tangent(A), P, atol=1e-12)
    raw = tangent(readout(F))
    raw = raw / np.linalg.norm(raw, 2)
    for name, i in masks.items():
        B = audit(F, i, raw, step=eta)
        print(
            "faces",
            k,
            name,
            B.measured_only,
            B.hidden_only,
            B.mixed,
            "raw harm",
            B.harm,
            flush=True,
        )
    # Independent prefixes for each trial. Same random features for all masks
    # and widths within a trial. No tail-exponent fit to tiny widths.
    for r in range(reps):
        rng = np.random.default_rng(100000 * k + seed + r)
        Draw = rng.standard_normal((max(widths), n + 1))
        for m in widths:
            W, a = Draw[:m, :-1].T, Draw[:m, -1]
            K = tangent(A, W, a)
            norm = np.linalg.norm(K, 2)
            for name, i in masks.items():
                diag = audit(F, i, K, step=eta)
                q = np.zeros(n, bool)
                q[i] = True
                assert diag.leakage <= diag.harm + 1e-10
                assert diag.harm <= diag.upper + 1e-10
                y = diag.witness
                # Deterministic sign. For strictly contracting masks the maximizing
                # vector is zero. Do not introduce only-positive directions there.
                if y[np.argmax(np.abs(y))] < 0:
                    y = -y
                if diag.harm < 1e-13:
                    y = np.zeros(n)
                lin = eta * K @ (q * y)

                def excess(move):
                    return float(np.sum(((y - move)[~q]) ** 2) - np.sum(y[~q] ** 2))

                assert abs(excess(lin) - diag.harm) < 1e-9

                def act(amp):
                    if not np.any(y):
                        return 0.0
                    move = network_step(A, W, a, amp * q * y, step=eta)
                    return excess(move / amp)

                yield dict(
                    faces=k,
                    mask=name,
                    rep=r,
                    m=m,
                    harm=diag.harm,
                    leak=diag.leakage,
                    upper=diag.upper,
                    small=act(1.0e-4),
                    actual=act(1.0),
                    norm=norm,
                    stable=int(norm * eta < 2.0),
                    harmful=int(diag.harm > 1.0e-12),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("evidence/width.csv"))
    p.add_argument("--reps", type=int, default=1024)
    p.add_argument(
        "--widths", type=int, nargs="+", default=[8, 32, 128, 512, 2048, 8192, 32768]
    )
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), args.out.open("w", newline="") as out:
        writer = None
        for F, masks in designs():
            for row in run(F, masks, args.reps, args.widths, 48169):
                if writer is None:
                    writer = csv.DictWriter(out, row.keys())
                    writer.writeheader()
                writer.writerow(row)
            out.flush()
