"""Retrospective exact-span check and harder comparison on the citation release."""

import csv, numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
from citation_eval import design, splits, fit, sse, correct


def run():
    D, X, ids, y, known = design()
    F = D["mx"]
    M = F.toarray()
    rows = []
    for rep, (s, i) in enumerate(splits(ids, known)):
        h = y[i]
        pred, copy, _ = fit(D, X, ids, i, h)
        L, v, rank, _ = np.linalg.lstsq(M[i], h, rcond=None)
        p = pred["tree"]
        predictions = {
            "latent": M[~i] @ L,
            "tree": p,
            "median": pred["median"],
            "mean": pred["mean"],
        }
        rec = {}
        for k in ["tree", "mean", "median"]:
            r = correct(F, i, h, pred[k])
            predictions[k + "_exact"] = r.prediction
            rec[k + "_gain"] = r.squared_change
        # One can detect and use integer group scores by rounding recovered weights.
        predictions["rounded"] = M[~i] @ np.round(L)
        # A stronger control uses the training median when no copied row exists.
        predictions["copy_med"] = np.where(copy, pred["copy_avg"], pred["median"])
        z = y[~i]
        row = dict(
            split=s, n=len(z), copy_count=sum(copy), rank=rank, identified_rows=0, **rec
        )
        # Dimension and identified query coordinates, only for the diagnostic.
        U, S, V = np.linalg.svd(M[i], full_matrices=False)
        row["identified_rows"] = int(
            np.sum(np.linalg.norm(M[~i] @ V[rank:].T, axis=1) < 1.0e-8)
        )
        for k, value in predictions.items():
            row[k] = sse(z, value)
        rows.append(row)
    # Full labels enter this membership test only after scoring. Verify with integers.
    w = np.rint(np.linalg.lstsq(M, y, rcond=None)[0]).astype(np.int64)
    print(
        "Full rank",
        np.linalg.matrix_rank(M),
        "exact",
        np.array_equal(M.astype(np.int64) @ w, y),
        "min",
        min(w),
    )
    print(
        *(
            f"{r['split']} n {r['n']} copies {r['copy_count']} identified {r['identified_rows']} rank {r['rank']} tree {r['tree'] / r['n']:.4g} exact {r['tree_exact'] / r['n']:.4g} least norm {r['latent'] / r['n']:.4g} median {r['median'] / r['n']:.4g} median+ {r['median_exact'] / r['n']:.4g}"
            for r in rows
        ),
        sep="\n",
    )
    with Path("evidence/citation_check.csv").open("w", newline="") as f:
        ds = csv.DictWriter(f, rows[0].keys())
        ds.writeheader()
        ds.writerows(rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
