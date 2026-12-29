"""Generate the manuscript's vector plot directly from aggregate trials."""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np


def make(dest):
    z = pd.read_csv("evidence/geometry.csv")
    out = [r"\begin{tikzpicture}[x=.995cm,y=.85cm,font=\footnotesize]"]
    for j, t in enumerate([1, 2, 3, 4, 5]):
        out.append(
            rf"\draw[ink!17] (0,{-j})--(6,{-j}) node[anchor=east,pos=0,text=ink] {{$10^{{-{t}}}$}};"
        )
    for j, t in enumerate([8, 32, 128, 512, 2048, 8192, 32768]):
        out.append(rf"\node[anchor=north,ink,font=\scriptsize] at ({j},-4.07) {{{t:,}}};")
    out.extend(
        [
            r"\node[anchor=south west,ink] at (-.05,.39) {Maximum increase in squared error on $J$};",
            r"\node[ink] at (3,-4.76) {Width $m$};",
        ]
    )
    for name, color, label, pos in [
        ("left_middle", "sea", "Two triangles", (3.1, -3.99)),
        ("full", "clay", "Three triangles", (4.6, -0.47)),
    ]:
        rows = z[z.name == name].groupby("m").harm.agg(["mean", "sem"])
        pts = []
        for i, x in enumerate(rows.itertuples()):
            y = np.log10(x.mean) + 1
            lo = np.log10(x.mean - 1.96 * x.sem) + 1
            hi = np.log10(x.mean + 1.96 * x.sem) + 1
            pts.append(f"({i},{y:.6f})")
            out.append(rf"\draw[{color},thick] ({i},{lo:.6f})--({i},{hi:.6f});")
        out.append(
            rf"\draw[{color},thick] plot[mark={'*' if name == 'full' else 'square*'},mark size=1.6pt] coordinates {{"
            + " ".join(pts)
            + "};"
        )
        if name == "left_middle":
            pos = (1.7, -3.15)
        out.append(rf"\node[{color},font=\footnotesize\bfseries] at {pos} {{{label}}};")
    out.append(r"\end{tikzpicture}")
    dest.write_text("\n".join(out) + "\n", encoding="ascii")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--dest", type=Path, default=Path("rates.tex"))
    make(a.parse_args().dest)
