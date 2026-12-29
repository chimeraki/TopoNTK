"""Trace the variable fraction of held-out SSE, using all paired real fits."""

import argparse
from pathlib import Path
import numpy as np
from summary import read


def make(dest):
    a = read("neural")
    z = a.groupby(["source", "rep", "objective"]).variable.transform("first")
    if z.min() <= 0:
        raise ValueError("Initial reducible error must be positive for ratios")
    a["remaining"] = a.variable / z
    q = a.groupby(["objective", "t"]).remaining.quantile([0.25, 0.50, 0.75]).unstack()
    assert (a.groupby(["objective", "t"]).size() == 25).all()
    lines = [r"\begin{tikzpicture}[x=.125cm,y=.58cm,font=\scriptsize]"]
    for j in range(0, 7, 2):
        ex = "1" if j == 0 else "10^{-" + str(j) + "}"
        lines.append(
            rf"\draw[ink!20] (0,{-j})--(50,{-j}) node[anchor=east,pos=0,text=ink] "
            + "{$"
            + ex
            + "$};"
        )
    for i in range(0, 51, 10):
        lines.append(rf"\node[anchor=north,ink] at ({i},-7.08) {{{i}}};")
    lines.extend(
        [
            r"\node[anchor=south west,ink,font=\footnotesize] at (0,.24) {Fraction of reducible error remaining};",
            r"\node[ink,font=\footnotesize] at (25,-8.14) {Training step};",
        ]
    )
    for key, color, x, y, label in [
        ("train", "clay", 34, -0.15, "Ordinary loss"),
        ("query", "sea", 23, -6.39, "Weighted loss"),
    ]:
        sub = q.loc[key]

        def path(quantile):
            return [f"({i},{np.log10(v):.6f})" for i, v in sub[quantile].items()]

        nodes = "--".join(path(0.25) + path(0.75)[::-1])
        lines.append(rf"\fill[{color}!13] " + nodes + r"--cycle;")
        lines.append(rf"\draw[{color},very thick] " + "--".join(path(0.5)) + ";")
        lines.append(rf"\node[{color},font=\scriptsize\bfseries] at ({x},{y}) {{{label}}};")
    lines.append(r"\end{tikzpicture}")
    dest.write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=Path("curves.tex"))
    make(p.parse_args().dest)
