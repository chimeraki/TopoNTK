"""A posteriori diagnostic of the two unit-step dynamics on the 25 training splits.

Only the measured data, the historical design and the fitted initial predictions
are used. No additional models or settings are selected.
"""
from pathlib import Path
import csv
import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from prepare import load, masks
from real_training import SMALL
from teams_eval import predictors
from topontk import SparseProjector, SparseReadout


def compare(C, observed, labels, g):
    P = SparseProjector(C)
    R = SparseReadout(C, observed)
    s = np.empty(C.shape[0])
    s[observed], s[~observed] = labels, g
    f = P(s)
    best = R.predict(labels, g)
    # The initial error relative to the best attainable signal has no
    # component on eigenvectors with h = 0 or h = 1, since f = P s.
    r = f.copy()
    r[observed] -= labels
    r[~observed] -= best
    delta = np.where(observed, r, 0.0)
    Hr = P(delta)
    baseline = r[~observed] @ r[~observed]
    if baseline <= 0:
        raise ArithmeticError("Zero variable error at initialization")
    mean_h = r[~observed] @ Hr[~observed] / baseline
    ordinary = np.sum((r - Hr)[~observed] ** 2) / baseline
    weighted = np.sum(Hr[~observed] ** 2) / baseline
    # Independent gradient computation using only observed data.
    value, gradient = R.loss_gradient(f[observed], labels)
    np.testing.assert_allclose(2 * value, baseline, rtol=1.0e-7)
    delta[observed] = gradient
    np.testing.assert_allclose(r - P(delta), Hr, atol=1e-8)
    np.testing.assert_allclose(ordinary - weighted, 1 - 2 * mean_h, atol=1e-8)
    return dict(variable=baseline, mean_h=mean_h, ordinary=ordinary, weighted=weighted)


def run(folder, dest):
    stats = []
    for name in SMALL:
        data = load(name, path=folder)
        for rep, i in enumerate(masks(name, data)):
            labels = data["y"][i]
            g = predictors(data["inp"], i, labels)["tree"]
            row = compare(data["C"], i, labels, g)
            stats.append(dict(source=name, rep=rep, **row))
    with dest.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    print("Number of splits with mean h < 0.5", sum(row["mean_h"] < 0.5 for row in stats))
    for key in ("mean_h", "ordinary", "weighted"):
        print(key, "min, median, max", np.quantile([r[key] for r in stats], [0, .5, 1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--dest", type=Path, default=Path("evidence/spectrum.csv"))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.cache, args.dest)

