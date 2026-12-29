"""Paired protocol on returning team measurements. No label is used as a predictor feature."""

import argparse, csv, sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import lsmr
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from topontk.observable import correct
from prepare import SOURCES, load, masks


def predictors(X, i, y):
    # y includes only the training observations, in increasing index order
    past = X[:, 0]
    model = HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=385,
        early_stopping=False,
    )
    model.fit(X[i], y)
    return {
        "zero": np.zeros((~i).sum()),
        "mean": np.full((~i).sum(), y.mean()),
        "history": past[~i] * ((past[i] @ y) / (past[i] @ past[i])),
        "tree": np.maximum(0.0, model.predict(X[~i])),
    }


def simple(C, ids, i, y, g):
    # Prior with identical support copying. Observed values agree on copies here.
    v = np.full(ids.max() + 1, np.nan)
    v[ids[i]] = y
    repl = v[ids[~i]]
    copy = ~np.isnan(repl)
    p = np.where(copy, repl, g)
    alive = np.asarray(C[i][y == 0].sum(0)).ravel() == 0
    forced = (C[~i] @ alive) == 0
    return p, np.where(forced, 0.0, p), forced, copy


def calculate(C, ids, X, i, y, full, method):
    # No query target available in this function.
    preds = predictors(X, i, y)
    g = preds["tree"]
    preds["copy"], preds["zero_rule"], forced, copy = simple(C, ids, i, y, g)
    if full:
        t0 = perf_counter()
        lat = lsmr(C[i], y, atol=1e-10, btol=1e-10, maxiter=5000)
        preds["latent"] = C[~i] @ lat[0]
        latent = (lat[1], lat[2], lat[3], perf_counter() - t0)
    else:
        latent = (0, 0, 0.0, 0.0)
    diag = []
    for mode in ["raw", "pruned"] if full else ["pruned"]:
        start = perf_counter()
        r = correct(C, i, y, g, nonnegative=(mode == "pruned"), solver=method)
        elapsed = perf_counter() - start
        preds[mode] = r.prediction
        diag.append((mode, r, elapsed))
    return preds, diag, forced, copy, latent


def sse(target, pred):
    r = target - pred
    return float(r @ r)


def run(d, scheme, frac, reps, output, method):
    data = load(d)
    output.mkdir(parents=True, exist_ok=True)
    file = output / (d + "_" + scheme + "_" + str(round(frac * 100)) + ".csv")
    rows = []
    full = frac == 0.5
    for seed, i in enumerate(masks(d, data, scheme, frac, reps)):
        C, ids, X = data["C"], data["ids"], data["inp"]
        y = data["y"][i]
        p, diag, forced, copy, latent = calculate(C, ids, X, i, y, full, method)
        # Unseal only once all predictions and predicted gains have been computed.
        z = data["y"][~i]
        assert np.all(z[forced] == 0)
        if scheme == "group":
            assert not copy.any()
        row = dict(
            source=d,
            scheme=scheme,
            frac=frac,
            rep=seed,
            edges=C.shape[0],
            teams=C.shape[1],
            train=i.sum(),
            n=len(z),
            nonzero=np.count_nonzero(z),
            forced=forced.sum(),
            copied=copy.sum(),
            remaining=sum(~forced & ~copy),
            ls_status=latent[0],
            ls_iter=latent[1],
            ls_resid=latent[2],
            ls_time=latent[3],
        )
        row.update({k: sse(z, v) for k, v in p.items()})
        rest = ~(forced | copy)
        for k in ["tree", "pruned", "zero", "zero_rule"]:
            row["rest_" + k] = sse(z[rest], p[k][rest])
        for k, r, t in diag:
            row[k + "_gain"] = r.squared_change
            row[k + "_mismatch"] = abs(row["tree"] - row[k] - r.squared_change)
            row[k + "_p"] = r.primal_residual
            row[k + "_d"] = r.dual_residual
            row[k + "_solver"] = r.solver
            row[k + "_iter"] = r.iterations
            row[k + "_s"] = t
            row[k + "_active"] = r.active_columns
            assert row[k + "_mismatch"] < 2e-6 * max(row["tree"], 1)
        rows.append(row)
        print(
            file.name,
            seed,
            "n",
            row["n"],
            "SSE",
            *(f"{k}:{row[k]:.4g}" for k in p),
            "gap",
            row["pruned_mismatch"],
            flush=True,
        )
        with file.open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--sources", nargs="+", default=SOURCES)
    a.add_argument("--schemes", nargs="+", default=["group", "uniform"])
    a.add_argument("--fractions", nargs="+", type=float, default=[0.5])
    a.add_argument("--out", type=Path, default=Path("evidence/teams"))
    a.add_argument("--reps", type=int, default=5)
    a.add_argument("--solver", default="auto")
    a.add_argument("--resume", action="store_true")
    args = a.parse_args()
    with threadpool_limits(limits=1):
        for d in args.sources:
            for frac in args.fractions:
                for scheme in args.schemes:
                    fp = args.out / (
                        d + "_" + scheme + "_" + str(round(frac * 100)) + ".csv"
                    )
                    if (
                        args.resume
                        and fp.exists()
                        and len(fp.read_text().splitlines()) == args.reps + 1
                    ):
                        continue
                    run(d, scheme, frac, args.reps, args.out, args.solver)
