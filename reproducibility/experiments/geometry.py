"""Keep graph, labels and randomness fixed. Vary fillings or signal semantics."""

from width import strip, readout, tangent, audit
from threadpoolctl import threadpool_limits
from pathlib import Path
from itertools import combinations
import csv, argparse
import numpy as np


def tetra():
    edges = list(combinations(range(4), 2))
    C = np.zeros((6, 4))
    for j, (a, b, c) in enumerate(combinations(range(4), 3)):
        C[[edges.index(e) for e in [(a, b), (a, c), (b, c)]], j] = [1, -1, 1]
    return C


def matched():
    A = strip(3)
    yield "strip", [0, 1, 4], {"middle": A[:, [1]], "left_middle": A[:, :2], "full": A}
    B = tetra()
    yield "tetra", [0, 5], {"oriented": B, "unsigned": np.abs(B)}


def simulate(reps, widths):
    for idx, (d, masks, designs) in enumerate(matched()):
        V = {name: readout(C, flat=True) for name, C in designs.items()}
        for k, C in designs.items():
            z = audit(C, masks, tangent(V[k]))
            print(d, k, z.measured_only, z.hidden_only, z.mixed, flush=True)
        n = len(C)
        for rep in range(reps):
            rng = np.random.default_rng(52600 + 10000 * idx + rep)
            feat = rng.standard_normal((max(widths), n + 1))
            for m in widths:
                W, a = feat[:m, :-1].T, feat[:m, -1]
                F = np.maximum(0, W)
                K = (F @ F.T + np.diag((W > 0) @ (a**2))) / m
                for key, C in designs.items():
                    val = audit(C, masks, V[key] @ K @ V[key].T)
                    assert (
                        val.leakage <= val.harm + 1.0e-10
                        and val.harm <= val.upper + 1.0e-10
                    )
                    yield dict(
                        design=d,
                        name=key,
                        m=m,
                        rep=rep,
                        harm=val.harm,
                        harmful=int(val.harm > 1e-12),
                        leak=val.leakage,
                        upper=val.upper,
                    )


def run_size(reps):
    # Disjoint signed triangular cycles. A mask reveals half of the triangles.
    # Apply a flat normalization directly in triangle coordinates.
    for r in (4, 8, 16, 32, 64, 128):
        n = 3 * r
        U = np.kron(np.eye(r), np.array([[1.0], [-1.0], [1.0]])) / np.sqrt(3.0)
        # V=P M^{-1/2}. Reduced-coordinate readout L=U^T M^{-1/2}.
        rho = 1 / (2 * np.pi)
        avg = U.T.mean(axis=1, keepdims=True)
        L = (U.T - avg) / np.sqrt(1 - rho) + avg / np.sqrt(1 - rho + rho * n)
        assert np.allclose(
            (1 - rho) * L @ L.T + rho * np.outer(L.sum(1), L.sum(1)), np.eye(r)
        )
        for rep in range(reps):
            rng = np.random.default_rng(11840 + 1000 * r + rep)
            widths = sorted(set([2 * r, 8 * r, 32 * r, 512, 2048]))
            Z = rng.standard_normal((max(widths), n + 1))
            W = Z[:, :-1]
            a = Z[:, -1]
            out = np.maximum(0, W) @ L.T
            for m in widths:
                q = (a[:m] ** 2) @ (W[:m] > 0)
                K = (out[:m].T @ out[:m] + (L * q) @ L.T) / m
                cross = np.linalg.norm(K[: r // 2, r // 2 :], 2)
                # No mixed modes: largest eigenvalue of [[s^2,-s],[-s,0]].
                harm = 0.5 * (cross**2 + cross * np.sqrt(cross**2 + 4))
                yield dict(rank=r, m=m, rep=rep, leak=cross, harm=harm)
        print("rank", r, flush=True)


def write(name, gen):
    with Path("evidence", name + ".csv").open("w", newline="") as f:
        w = None
        for row in gen:
            if w is None:
                w = csv.DictWriter(f, row.keys())
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=1024)
    p.add_argument("--size-reps", type=int, default=128)
    args = p.parse_args()
    Path("evidence").mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        write("geometry", simulate(args.reps, [8, 32, 128, 512, 2048, 8192, 32768]))
        write("dimension", run_size(args.size_reps))
