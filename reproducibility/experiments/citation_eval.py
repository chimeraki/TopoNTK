"""An independent diagnostic on the released collaboration complex."""

import csv
from itertools import combinations
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr
from citations import fetch
from prepare import unique_support
from open_eval import pick_inner, soft, fit_latent
from teams_eval import sse, predictors
from threadpoolctl import threadpool_limits


def design():
    s = fetch("simplices")
    order = sorted(s[1], key=s[1].get)
    assert [s[1][e] for e in order] == list(range(len(order)))
    # A simplex is maximal if it has no coface of dimension one higher.
    mx = []
    for k in range(1, len(s)):
        has_up = {
            z.difference([v]) for z in (s[k + 1] if k + 1 < len(s) else []) for v in z
        }
        mx += sorted(set(s[k]) - has_up, key=s[k].get)

    def make(groups):
        r, c = [], []
        for j, team in enumerate(groups):
            for u in combinations(sorted(team), 2):
                r.append(s[1][frozenset(u)])
                c.append(j)
        a = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(order), len(groups)))
        a.sort_indices()
        return a

    F = make(mx)
    T = make(sorted(s[2], key=s[2].get))
    nodes = sorted(s[0], key=s[0].get)
    en = np.array([[s[0][frozenset([u])] for u in sorted(e)] for e in order])
    E = sp.csr_matrix(
        (np.ones(en.size), (np.repeat(np.arange(len(en)), 2), en.ravel())),
        shape=(len(order), len(nodes)),
    )
    deg = np.bincount(en.ravel())
    adj = E.T @ E
    adj.setdiag(0)
    adj.eliminate_zeros()
    mutual = np.asarray((adj @ adj)[en[:, 0], en[:, 1]]).ravel()
    sizes = np.array(list(map(len, mx)))
    X = np.column_stack(
        [
            F @ np.ones(len(mx)),
            T @ np.ones(T.shape[1]),
            F @ sizes,
            F @ (sizes**2),
            np.sort(deg[en], axis=1),
            mutual,
        ]
    )
    assert X.shape == (len(order), 7) and (X[:, 0] >= 1).all()
    ids = unique_support(F)
    known = fetch("percentage_30_known_values")[1]
    i = np.zeros(len(order), bool)
    for e, id in known.items():
        assert s[1][e] == id
        i[id] = True
    # Only the edge labels. Higher- and lower-dimensional citation data never enter.
    q = fetch("cochains")[1]
    y = np.array([q[e] for e in order], float)
    return {"mx": F, "tri": T, "graph": E}, X, ids, y, i


def splits(ids, i):
    yield "release", i
    for r in range(5):
        classes = np.random.default_rng(883000 + r).permutation(ids.max() + 1)
        yield "group" + str(r), np.isin(ids, classes[: int(0.7 * len(classes))])


def neighbors(D, i, h):
    T = D[~i] @ D[i].T
    denom = T @ np.ones(len(h))
    return np.divide(T @ h, denom, out=np.full(len(denom), h.mean()), where=denom > 0)


def fit(D, X, ids, i, h):
    F, _T, E = D["mx"], D["tri"], D["graph"]
    g = predictors(X, i, h)["tree"]
    out = {
        "mean": np.full(len(g), h.mean()),
        "median": np.full(len(g), np.median(h)),
        "tree": g,
        "graph_avg": neighbors(E, i, h),
        "group_avg": neighbors(F, i, h),
    }
    count = np.bincount(ids[i], minlength=ids.max() + 1)
    value = np.bincount(ids[i], h, minlength=len(count))
    copy = count[ids[~i]] > 0
    out["copy_avg"] = np.where(
        copy, (value / np.maximum(1, count))[ids[~i]], out["group_avg"]
    )
    diag = {}
    for key, C in D.items():
        for l in [1e-4, 0.01, 0.1, 1.0, 10.0, 100.0]:
            w = lsmr(
                C[i], h - h.mean(), damp=np.sqrt(l), atol=1e-10, btol=1e-10, maxiter=5000
            )
            if w[1] not in (0, 1, 2, 4, 5):
                raise RuntimeError(w[:4])
            out[key + "_ridge" + str(l)] = C[~i] @ w[0] + h.mean()
        if key == "graph":
            continue
        for name, prior in [("tree", g), ("mean", out["mean"])]:
            values, diagnostics = soft(C, i, h, prior)
            for a, b in values.items():
                out[key + "_" + name + "_a" + str(a)] = b
            z = np.zeros(len(i))
            z[i], z[~i] = h, prior
            w, _ = fit_latent(C, z)
            out[key + "_" + name + "_step"] = C[~i] @ w
        _, diag[key + "_res"] = fit_latent(C[i], h)
    return out, copy, diag


def predict(D, X, ids, i, h, seed):
    train = pick_inner(i, ids, seed)
    pred = fit(D, X, ids, train, h[train[i]])[0]
    inner = {k: sse(h[~train[i]], v[i[~train]]) for k, v in pred.items()}
    p, c, d = fit(D, X, ids, i, h)
    for name in [
        "mx_ridge",
        "tri_ridge",
        "graph_ridge",
        "mx_tree_a",
        "tri_tree_a",
        "mx_mean_a",
        "tri_mean_a",
    ]:
        options = [k for k in pred if k.startswith(name)]
        k = min(options, key=inner.get)
        p[name + "_cv"] = p[k]
        d[name + "_selected"] = k[len(name) :]
    return p, c, d


if __name__ == "__main__":
    Path("evidence").mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        D, X, ids, y, known = design()
        print({k: v.shape for k, v in D.items()}, len(np.unique(ids)), len(ids))
        rows = []
        for r, (s, i) in enumerate(splits(ids, known)):
            p, c, d = predict(D, X, ids, i, y[i], 883100 + r)
            z = y[~i]
            row = dict(split=s, n=len(z), copied=c.sum(), **d)
            for k, v in p.items():
                row[k] = sse(z, v)
                row["mae_" + k] = np.abs(z - v).sum()
            for key, C in D.items():
                row[key + "_dev"] = fit_latent(C, y)[1]
            print(
                s,
                c.sum(),
                *(
                    f"{k}={row[k] / len(z):.4g}"
                    for k in [
                        "mean",
                        "median",
                        "tree",
                        "graph_avg",
                        "group_avg",
                        "copy_avg",
                        "mx_ridge_cv",
                        "tri_ridge_cv",
                        "mx_tree_a_cv",
                        "tri_tree_a_cv",
                        "mx_tree_step",
                    ]
                ),
                flush=True,
            )
            rows.append(row)
        with Path("evidence/citations.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
