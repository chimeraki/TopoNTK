"""Open-roster stress test. Outer labels are never used to fit any model."""

import argparse, csv
import numpy as np
from scipy.sparse.linalg import lsmr
from pathlib import Path
from prepare import SOURCES, load, masks
from teams_eval import predictors, sse, correct
from threadpoolctl import threadpool_limits
from time import perf_counter

GRID = [1.0, 0.5, 0.1, 0.01]


def pick_inner(i, ids, seed):
    val = np.unique(ids[i])
    t = np.random.default_rng(seed).permutation(val)
    which = np.zeros(ids.max() + 1, dtype=bool)
    which[t[: int(0.7 * len(t))]] = True
    return which[ids] & i


def fit_latent(C, h):
    x, s, it, res = lsmr(C, h, atol=5e-11, btol=5e-11, maxiter=9000)[:4]
    if s not in [0, 1, 2, 4, 5]:
        raise RuntimeError((s, it, res))
    return x, float(res)


def soft(C, i, h, g, options=GRID):
    out, diag = {}, {}
    for a in options:
        if a == 1:
            out[a] = g
        else:
            diag[a] = correct(C, i, h, g, damping=a)
            out[a] = diag[a].prediction
    return out, diag


def select(C, i, h, X, ids, seed):
    # i indexes outer observations, h contains only these values.
    train = pick_inner(i, ids, seed)
    rhs = h[train[i]]
    r = predictors(X, train, rhs)["tree"]
    out, _ = soft(C, train, rhs, r)
    k = i[~train]
    return min(out, key=lambda a: sse(h[~train[i]], out[a][k]))


def predict(d, C, X, i, h, ids, seed):
    chosen = select(C, i, h, X, ids, seed)
    base = predictors(X, i, h)
    g = base["tree"]
    out, diag = soft(C, i, h, g)
    w, obsdist = fit_latent(C[i], h)
    base["latent"] = C[~i] @ w
    g.copy()
    hh = np.zeros(len(i))
    hh[i] = h
    hh[~i] = g
    w, hdist = fit_latent(C, hh)
    base["step"] = C[~i] @ w
    for a, p in out.items():
        base["a" + str(a)] = p
    base["cv"] = out[chosen]
    return base, diag, dict(chosen=chosen, obsdist=obsdist, hdist=hdist)


def run(d, outpath, reps):
    data = load(d)
    C = data["C"]
    y = data["open_y"]
    rows = []
    for r, i in enumerate(masks(d, data, reps=reps)):
        t = perf_counter()
        p, diag, info = predict(
            d, C, data["inp"], i, y[i], data["ids"], 781000 + 100 * SOURCES.index(d) + r
        )
        elapsed = perf_counter() - t
        # For evaluation only. Computation is kept outside the training functions.
        if r == 0:
            _, dist = fit_latent(C, y)
        z = y[~i]
        row = dict(
            source=d,
            rep=r,
            n=len(z),
            norm=np.linalg.norm(y),
            trainnorm=np.linalg.norm(y[i]),
            full_dist=dist,
            elapsed=elapsed,
            **info,
        )
        row.update({k: sse(z, v) for k, v in p.items()})
        for a, ans in diag.items():
            k = "a" + str(a)
            row[k + "_thresh"] = ans.break_even_radius
            row[k + "_rad"] = ans.radius
            row[k + "_bound"] = ans.lower_gain(dist)
            row[k + "_step"] = ans.squared_change
            row[k + "_dual"] = ans.dual_norm
            row[k + "_p"] = ans.primal_residual
            row[k + "_d"] = ans.dual_residual
            if row["tree"] - row[k] < row[k + "_bound"] - 2e-6 * max(1, row["zero"]):
                raise ArithmeticError("lower bound failed")
        rows.append(row)
        print(
            d,
            r,
            round(elapsed, 2),
            info,
            "y deviation",
            round(dist, 3),
            *(f"{k}={row[k]:.5g}" for k in ("tree", "step", "a0.01", "a0.5", "cv")),
            flush=True,
        )
        with outpath.open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--sources", nargs="+", default=SOURCES)
    a.add_argument("--reps", type=int, default=5)
    a.add_argument("--out", type=Path, default=Path("evidence/open"))
    a.add_argument("--resume", action="store_true")
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for d in args.sources:
            path = args.out / (d + ".csv")
            if (
                args.resume
                and path.exists()
                and len(path.read_text().splitlines()) == args.reps + 1
            ):
                continue
            run(d, path, args.reps)
