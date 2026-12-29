"""Aggregate evidence. Run in the kit root with the distributed CSV files."""

from pathlib import Path
import numpy as np, pandas as pd
from prepare import SOURCES


def read(dir):
    return pd.concat(
        [pd.read_csv(x) for x in sorted(Path("evidence", dir).glob("*.csv"))],
        ignore_index=True,
    )


def gain_ratio(a, b):
    return 100 * (1 - a / b)


def print_table(x, n=4):
    print(x.round(n).to_string())


def summary():
    a = read("teams")
    print("Masks", len(a), "of 300")
    assert len(a) == 300
    main = a[(a.scheme == "group") & (a.frac == 0.5)]
    print(
        "Exact paired improvements and ties",
        sum(main.pruned_gain > 1.0e-8),
        sum(main.pruned_gain <= 1.0e-8),
    )
    print(
        "Max absolute/relative mismatch",
        a.pruned_mismatch.max(),
        (a.pruned_mismatch / a.tree.clip(lower=1)).max(),
    )
    print(
        "Max relative both",
        max((a[k + "_mismatch"] / a.tree.clip(lower=1)).max() for k in ["pruned", "raw"]),
    )
    print("Largest remaining query count", a.remaining.max())
    agg = main.groupby("source").sum(numeric_only=True).reindex(SOURCES)
    ext = read("expanded").groupby("source").sum(numeric_only=True).reindex(SOURCES)
    print("SSE/energy and paired improvement, pooled per source")
    d = agg[["tree", "zero_rule", "latent", "raw", "pruned"]].div(agg.zero, axis=0)
    d["latent+history"] = ext.ls_offset_zero / ext.zero
    d["gain"] = gain_ratio(agg.pruned, agg.tree)
    d["net"] = gain_ratio(agg.rest_pruned, agg.rest_tree)
    d["rawgain"] = gain_ratio(agg.raw, agg.tree)
    d["sd"] = gain_ratio(main.pruned, main.tree).groupby(main.source).std().reindex(SOURCES)
    print_table(d)
    print("Sensitivity, 20/50/80")
    u = a.groupby(["source", "scheme", "frac"]).sum(numeric_only=True)
    print_table(gain_ratio(u.pruned, u.tree).unstack([1, 2]).reindex(SOURCES), 2)
    print("Open study")
    v = read("open")
    print(
        "Measured inconsistency minimum",
        v.obsdist.min(),
        "fraction of obs norm",
        (v.obsdist / v.trainnorm).min(),
    )
    print(
        "Wins/losses/ties",
        sum(v.cv < v.tree - 1.0e-7),
        sum(v.cv > v.tree + 1.0e-7),
        sum(abs(v.cv - v.tree) <= 1.0e-7),
    )
    w = v.groupby("source").sum(numeric_only=True).reindex(SOURCES)
    print_table(
        100 * (1 - w[["step", "a0.01", "a0.1", "a0.5", "cv"]].div(w.tree, axis=0)), 3
    )
    print("Timings")
    times = read("speed")
    assert times.success.min() == 1
    scores = times.groupby(["source", "rep", "method"]).time.median().unstack()
    print_table(scores.groupby("source").median(), 5)
    print(
        "Small speed ratios",
        scores.dropna().div(scores.dropna().direct, axis=0).median().round(3),
    )
    b = scores.loc["coauth-DBLP"]
    print("DBLP time", b.median().round(3), "ratio", np.median(b.cg / b.direct))
    print("Neural")
    q = read("neural")
    print(
        "Maximum mismatch",
        q.mismatch.max(),
        "relative",
        (q.mismatch / q.tree.clip(lower=1)).max(),
    )
    for name in ("train", "query"):
        z = q[q.objective == name].copy()
        w = z.groupby(["source", "rep"])
        print(
            name,
            [
                (key, int(sum(w[key].diff() > 1.0e-7)))
                for key in ["raw", "deployed", "train"]
            ],
        )
        goal = z[z.t == 50].groupby("source").sum(numeric_only=True)
        init = z[z.t == 0].groupby("source").sum(numeric_only=True)
        print_table(
            pd.DataFrame(
                dict(
                    average_setup=goal.setup_s / 5,
                    average_fit=goal.fit_s / 5,
                    left=100 * goal.variable / init.variable,
                    relative_total=100 * goal.deployed / init.deployed,
                    err_before=init.deployed / init.n,
                    err_after=goal.deployed / goal.n,
                )
            ),
            6,
        )
    f = q[q.t == 50].pivot_table(
        values=["variable", "deployed"], index=["source", "rep"], columns="objective"
    )
    print("Variable wins", sum(f.variable["query"] < f.variable.train), "of", len(f))
    print(
        "Raw net improvements by source",
        gain_ratio(
            f.deployed["query"].groupby(level=0).sum(),
            f.deployed.train.groupby(level=0).sum(),
        ),
    )
    print("Extra comparisons")
    for g, k, prior in [("messages", "kind", "initial"), ("kernels", "kernel", "sse")]:
        z = read(g)
        ag = z.groupby(["source", k]).sum(numeric_only=True)
        print(g, len(z), sum(z.deleted < z[prior] - 1.0e-7))
        print_table(ag[[prior, "deleted"]].div(ag.zero, axis=0).unstack(), 4)
    c = pd.read_csv("evidence/citation_check.csv")
    avg = c[1:].sum(numeric_only=True)
    print(
        "Citation grouped MSE",
        avg[
            ["tree", "tree_exact", "median", "median_exact", "mean", "mean_exact", "latent"]
        ]
        / avg.n,
    )
    print("Fixed step")
    f = pd.read_csv("evidence/fixed.csv")
    print_table(
        f.groupby(["case", "m"]).agg(
            {
                "scaled": ["mean", "std"],
                "positive": "mean",
                "harmful": "mean",
                "gate": "mean",
            }
        ),
        6,
    )
    print("Trajectories")
    t = pd.read_csv("evidence/trajectories.csv")
    print_table(t.groupby(["mode", "m"])[["harm", "tangent", "harmful"]].mean(), 7)
    print("Size")
    g = pd.read_csv("evidence/dimension.csv")
    print_table(g.groupby(["rank", "m"]).harm.mean().unstack(), 5)


if __name__ == "__main__":
    summary()
