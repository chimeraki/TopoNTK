"""Matrix-free, training-tuned comparisons for the five medium-sized complexes."""

import argparse, csv
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits
from open_eval import pick_inner
from prepare import SOURCES, load, masks
from real_training import SMALL, SparseProjector
from teams_eval import sse, correct


def operators(C, u, v, past):
    n = len(u)
    E = sp.csr_matrix((np.ones(2 * n), (np.tile(np.arange(n), 2), np.r_[u, v])))
    P = SparseProjector(C)
    CT = C.T
    ET = E.T
    d = np.diff(C.indptr)
    rho = 1 / (2 * np.pi)

    def raw(x):
        a = C @ (CT @ x)
        return C @ (CT @ ((1 - rho) * a + rho * a.sum()))

    # tr((CC')^2)=sum d^2+2 sum d for distinct triples; V 1=3d.
    s = (1 - rho) * np.mean(d**2 + 2 * d) + 9 * rho * np.mean(d**2)
    return {
        "graph": (lambda x: E @ (ET @ x), 2.0),
        "group": (lambda x: C @ (CT @ x), d.mean()),
        "weighted": (lambda x: C @ (past * (CT @ x)), np.mean(C @ past)),
        "raw": (raw, s),
        "flat": (P, 1.0),
    }


def fit(operator, i, y, h, lamb, center):
    f, scale = operator
    mean = h * ((h[i] @ y) / (h[i] @ h[i])) if center else np.zeros(len(i))
    rhs = y - mean[i]

    def apply(x):
        a = np.zeros(len(i))
        a[i] = x
        return f(a)

    count = 0

    def matvec(x):
        nonlocal count
        count += 1
        return apply(x)[i] + scale * lamb * x

    sol, status = cg(
        LinearOperator((len(y), len(y)), matvec, dtype=float),
        rhs,
        atol=1.0e-10,
        rtol=1.0e-7,
        maxiter=20000,
    )
    if status:
        raise ArithmeticError(f"kernel system did not converge {status}")
    return np.maximum(0.0, (mean + apply(sol))[~i]), count


def select(ops, i, y, h, ids, seed):
    train = pick_inner(i, ids, seed)
    outputs, diag = {}, {}
    for name, k in ops.items():
        vals = {}
        tic = perf_counter()
        steps = 0
        for center in (False, True):
            for ridge in (10.0, 1.0, 0.1, 0.01, 0.001):
                trial, it = fit(k, train, y[train[i]], h, ridge, center)
                steps += it
                vals[(ridge, center)] = sse(y[~train[i]], trial[i[~train]])
        ridge, center = min(vals, key=vals.get)
        outputs[name], it = fit(k, i, y, h, ridge, center)
        diag[name] = dict(
            ridge=ridge, center=int(center), steps=steps + it, elapsed=perf_counter() - tic
        )
    return outputs, diag


def run(d, path, reps):
    t = load(d)
    C = t["C"]
    rows = []
    operators_all = operators(C, t["edge0"], t["edge1"], t["prev"])
    for r, i in enumerate(masks(d, t, reps=reps)):
        tic = perf_counter()
        p, diag = select(
            operators_all,
            i,
            t["y"][i],
            t["inp"][:, 0],
            t["ids"],
            781000 + 100 * SOURCES.index(d) + r,
        )
        z = t["y"][~i]
        for k, pred in p.items():
            row = dict(
                source=d,
                rep=r,
                n=len(z),
                kernel=k,
                zero=float(z @ z),
                sse=sse(z, pred),
                **diag[k],
            )
            for label, kill in [("free", False), ("deleted", True)]:
                adj = correct(C, i, t["y"][i], pred, nonnegative=kill)
                row[label] = sse(z, adj.prediction)
                row[label + "_gain"] = adj.squared_change
                assert abs(row["sse"] - row[label] - adj.squared_change) < 2.0e-6 * max(
                    1.0, row["zero"]
                )
            rows.append(row)
        print(
            d,
            r,
            round(perf_counter() - tic, 3),
            *(f"{k}={sse(z, b) / (z @ z):.4g}" for k, b in p.items()),
            flush=True,
        )
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--sources", nargs="+", default=SMALL)
    a.add_argument("--out", type=Path, default=Path("evidence/kernels"))
    a.add_argument("--resume", action="store_true")
    a.add_argument("--reps", type=int, default=5)
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        for d in args.sources:
            path = args.out / (d + ".csv")
            if (
                args.resume
                and path.exists()
                and len(path.read_text().splitlines()) == 5 * args.reps + 1
            ):
                continue
            run(d, path, args.reps)
