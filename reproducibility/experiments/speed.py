"""Wall time to matching query vectors. Includes setup for every solver.

The stopping decision uses a numerical reference to measure time to tolerance.
This benchmark does not time the training of the common input predictor.
"""

import argparse, csv, gc
import numpy as np
from time import perf_counter
from pathlib import Path
from statistics import median
from threadpoolctl import threadpool_limits
from prepare import load, masks
from teams_eval import correct, predictors
from real_training import SMALL, SparseProjector


def iterative(C, i, y, g, ref, tol, method, limit):
    n = len(i)
    P = SparseProjector(C)
    h = np.zeros(n)
    h[i] = y
    h[~i] = g
    p = P(h)[~i]
    if np.linalg.norm(p - ref) <= tol:
        return p, 1
    if method == "clamp":
        for t in range(2, limit + 1):
            h[~i] = p
            p = P(h)[~i]
            if np.linalg.norm(p - ref) <= tol:
                return p, t
    elif method == "cg":
        r = p - g
        p = g.copy()
        d = r.copy()
        h[i] = 0
        rs = r @ r
        for t in range(2, limit + 1):
            h[~i] = d
            z = d - P(h)[~i]
            denom = d @ z
            if denom <= 0:
                break
            alpha = rs / denom
            p += alpha * d
            if np.linalg.norm(p - ref) <= tol:
                return p, t
            r -= alpha * z
            val = r @ r
            d = r + (val / rs) * d
            rs = val
    return p, -1


def measure(C, i, y, g, ref, tol, method, limit):
    gc.collect()
    start = perf_counter()
    if method in ("cg", "clamp"):
        p, it = iterative(C, i, y, g, ref, tol, method, limit)
    else:
        ans = correct(C, i, y, g, solver=method)
        p = ans.prediction
        it = ans.iterations
    elapsed = perf_counter() - start
    return elapsed, it, np.linalg.norm(p - ref)


def run(d, out, reps, repeats, relative):
    data = load(d)
    C = data["C"]
    rows = []
    big = d == "coauth-DBLP"
    for rep, i in enumerate(masks(d, data, reps=reps)):
        y = data["y"][i]
        g = predictors(data["inp"], i, y)["tree"]
        ref = correct(C, i, y, g, solver="direct").prediction
        scale = max(np.linalg.norm(ref - g), 1.0)
        tol = scale * relative
        # Independent Krylov check of the reference before timing.
        if not big:
            check = correct(C, i, y, g, solver="minres")
            assert np.linalg.norm(check.prediction - ref) < tol * 0.01
        opts = ["direct", "cg", "clamp", "minres"] if not big else ["direct", "cg"]
        for k in range(repeats):
            for m in np.random.default_rng(71000 + 10 * rep + k).permutation(opts):
                t, it, err = measure(C, i, y, g, ref, tol, m, 4000)
                rows.append(
                    dict(
                        source=d,
                        rep=rep,
                        repeat=k,
                        method=m,
                        time=t,
                        iterations=it,
                        distance=err,
                        scale=scale,
                        rel_error=err / scale,
                        tol=relative,
                        success=int(err / scale <= relative),
                        edges=len(i),
                    )
                )
        print(
            d,
            rep,
            *(
                f"{m} {median(row['time'] for row in rows if row['rep'] == rep and row['method'] == m):.5g}s {next(row['iterations'] for row in rows if row['rep'] == rep and row['method'] == m)}"
                for m in opts
            ),
            flush=True,
        )
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--sources", nargs="+", default=SMALL)
    a.add_argument("--out", type=Path, default=Path("evidence/speed"))
    a.add_argument("--reps", type=int, default=5)
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--tolerance", type=float, default=1.0e-5)
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        for d in args.sources:
            run(d, args.out / (d + ".csv"), args.reps, args.repeats, args.tolerance)
