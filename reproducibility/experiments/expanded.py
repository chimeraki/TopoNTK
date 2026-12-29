"""Expanded comparisons for the primary reconstruction masks."""

import argparse, csv
from time import perf_counter
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from teams_eval import sse, correct, predictors
from prepare import SOURCES, load, masks
from open_eval import fit_latent


def solve(F, i, y, w0=None):
    A = F[i]
    if w0 is None:
        w0 = np.zeros(F.shape[1])
    w, res = fit_latent(A, y - A @ w0)
    if res > 2.0e-6 * max(np.linalg.norm(y), 1.0):
        raise RuntimeError("inexact latent fit")
    return F[~i] @ (w + w0)


def estimate(C, X, prev, i, y):
    before = perf_counter()
    p = predictors(X, i, y)
    tree_time = perf_counter() - before
    # Same observed-zero assumption for all latent controls.
    active = C[i][y == 0].getnnz(axis=0) == 0
    R = C[:, active]
    p["ls"] = solve(C, i, y)
    p["ls_zero"] = solve(R, i, y)
    theta = (X[i, 0] @ y) / (X[i, 0] @ X[i, 0])
    p["ls_offset"] = solve(C, i, y, theta * prev)
    p["ls_offset_zero"] = solve(R, i, y, theta * prev[active])
    results = {}
    # No labels outside i enter predictors or corrections.
    for k in ("zero", "history", "tree", "ls"):
        controls = [False, True] if k not in ("ls",) else [True]
        for prune in controls:
            label = k + ("_deleted" if prune else "_free")
            before = perf_counter()
            r = correct(R if prune else C, i, y, p[k])
            elapsed = perf_counter() - before
            p[label] = r.prediction
            results[label] = (r.squared_change, elapsed)
    return p, results, tree_time


def evaluate(d, path, reps):
    data = load(d)
    rows = []
    for k, i in enumerate(masks(d, data, reps=reps)):
        start = perf_counter()
        p, results, tree_time = estimate(
            data["C"], data["inp"], data["prev"], i, data["y"][i]
        )
        z = data["y"][~i]
        row = dict(source=d, rep=k, n=len(z), tree_time=tree_time)
        row.update({key: sse(z, v) for key, v in p.items()})
        row.update({"positive_" + key: sse(z, np.maximum(v, 0)) for key, v in p.items()})
        for key, (gain, elapsed) in results.items():
            err = abs(gain - (row[key.split("_")[0]] - row[key]))
            if err > 2.0e-6 * max(1, row["zero"]):
                raise RuntimeError("predicted gain disagrees")
            row[key + "_gap"] = err
            row[key + "_time"] = elapsed
        print(
            d,
            k,
            round(perf_counter() - start, 2),
            *(
                f"{key}:{row[key]:.4g}"
                for key in (
                    "ls",
                    "ls_zero",
                    "ls_offset_zero",
                    "zero_deleted",
                    "ls_deleted",
                    "history_deleted",
                    "tree_deleted",
                )
            ),
            flush=True,
        )
        rows.append(row)
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--sources", nargs="+", default=SOURCES)
    a.add_argument("--out", type=Path, default=Path("evidence/expanded"))
    a.add_argument("--reps", type=int, default=5)
    a.add_argument("--resume", action="store_true")
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        for d in args.sources:
            f = args.out / (d + ".csv")
            if (
                args.resume
                and f.exists()
                and len(f.read_text().splitlines()) == args.reps + 1
            ):
                continue
            evaluate(d, f, args.reps)
