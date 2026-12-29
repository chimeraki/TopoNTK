"""Write the small numeric table bodies from the released per-split records."""

from pathlib import Path
import argparse
from summary import read
from prepare import SOURCES
import numpy as np

names = [
    "High school",
    "Primary school",
    "Enron",
    "EU email",
    "Ubuntu tags",
    "Math tags",
    "Ubuntu threads",
    "Math threads",
    "Bills",
    "DBLP",
]


def number(x, n=3):
    return f"{x:.{n}f}" if np.isfinite(x) else "--"


def make(dest):
    dest.mkdir(exist_ok=True, parents=True)
    a = read("teams")
    main = a[(a.scheme == "group") & (a.frac == 0.5)]
    ext = read("expanded").groupby("source").sum(numeric_only=True)
    stress = read("open").groupby("source").sum(numeric_only=True)
    paired = main.groupby("source").sum(numeric_only=True)
    shift = a.groupby(["source", "scheme", "frac"]).sum(numeric_only=True)
    sd = (100 * (1 - main.pruned / main.tree)).groupby(main.source).std()

    def write(name, items):
        with (dest / (name + ".tex")).open("w", encoding="ascii") as f:
            for row in items:
                f.write(" & ".join(row) + r"\\" + "\n")

    trial = []
    other = []
    for d, label in zip(SOURCES, names):
        u = ext.loc[d]
        b = paired.loc[d]
        vals = [u.history, u.tree, u.ls, u.ls_offset_zero, u.tree_free, u.tree_deleted]
        trial.append(
            [label, f"{int(b.edges / 5):,}", f"{int(b.teams / 5):,}"]
            + [number(v / b.zero if b.zero else np.nan) for v in vals]
            + [number(sd[d], 2)]
        )
        vals = []
        for s in ("group", "uniform"):
            for p in (0.2, 0.5, 0.8):
                x = shift.loc[(d, s, p)]
                vals.append(number(100 * (1 - x.pruned / x.tree) if x.tree else np.nan, 2))
        v = stress.loc[d]
        other.append(
            [label] + vals + [number(100 * (1 - v[k] / v.tree), 2) for k in ["a0.01", "cv"]]
        )
    write("controls", trial)
    write("splits", other)
    trial = []
    for group, key, before, order in [
        (
            "kernels",
            "kernel",
            "sse",
            {
                "graph": "Vertex",
                "group": "Group",
                "weighted": "History-weighted",
                "raw": "Raw TopoNTK",
                "flat": "Projector",
            },
        ),
        (
            "messages",
            "kind",
            "initial",
            {"vertex": "Vertex network", "vertex_team": "Vertex + team network"},
        ),
    ]:
        p = read(group).groupby(["source", key]).sum(numeric_only=True)
        for model, desc in order.items():
            row = [desc]
            for j in [0, 1, 2, 3, 8]:
                b = p.loc[(SOURCES[j], model)]
                row.append(number(b[before] / b.zero) + " / " + number(b.deleted / b.zero))
            trial.append(row)
    write("models", trial)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--dest", type=Path, default=Path("tables"))
    make(a.parse_args().dest)
