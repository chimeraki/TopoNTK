"""Rebuild the experimental evidence. Run only in a working copy of the supplement."""

from pathlib import Path
import argparse
import subprocess
import sys


def run(script, *args):
    cmd = [
        sys.executable,
        "-u",
        str(Path("experiments", script + ".py")),
        *[str(x) for x in args],
    ]
    print("Running", *cmd[2:], flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "small",
            "figures",
            "controlled",
            "teams",
            "comparisons",
            "citations",
            "timing",
            "all",
        ],
    )
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing Cornell archives and check before extraction.",
    )
    a = p.parse_args()
    Path("evidence").mkdir(exist_ok=True)
    if a.stage == "small":
        src = ["email-Enron"]
        if a.fetch:
            run("fetch", "--data", a.data, "--sources", *src)
        run("prepare", "--data", a.data, "--sources", *src, "--force")
        run(
            "teams_eval",
            "--sources",
            *src,
            "--schemes",
            "group",
            "--out",
            "local_check/teams",
        )
        run("real_training", "--sources", *src, "--reps", 1, "--out", "local_check/neural")
        import csv
        import math

        for path, fields in [
            ("teams/email-Enron_group_50.csv", ["tree", "zero_rule", "raw", "pruned"]),
            ("neural/email-Enron.csv", ["train", "variable", "deployed", "raw"]),
        ]:
            with Path("local_check", path).open() as f:
                generated = list(csv.DictReader(f))
            with Path("evidence", path).open() as f:
                reference = list(csv.DictReader(f))
            if path.startswith("neural/"):
                reference = [r for r in reference if r["rep"] == "0"]
                keys, expected = ["rep", "objective", "t"], 102
            else:
                keys, expected = ["source", "scheme", "rep"], 5
            if len(generated) != expected or len(reference) != expected:
                raise ValueError(f"Unexpected row count {path}")
            for row, ref in zip(generated, reference, strict=True):
                if any(row[k] != ref[k] for k in keys):
                    raise ValueError(f"Mismatched trial {path}")
                for k in fields:
                    x, y = float(row[k]), float(ref[k])
                    if not (math.isfinite(x) and math.isfinite(y)) or abs(
                        x - y
                    ) > 1.0e-6 * max(1.0, abs(y)):
                        raise ValueError(f"Numerical discrepancy {path} {k}")
        print("Small real-data replay agrees with the packaged results.")
        return
    if a.stage in ("teams", "comparisons", "timing", "all"):
        if a.fetch:
            run("fetch", "--data", a.data)
        run("prepare", "--data", a.data, "--force")
    if a.stage in ("controlled", "all"):
        for name in ["geometry", "width", "fixed", "trajectories", "annulus"]:
            run(name)
    if a.stage in ("teams", "all"):
        tags = ["tags-ask-ubuntu", "tags-math-sx"]
        rest = [
            "contact-high-school",
            "contact-primary-school",
            "email-Enron",
            "email-Eu",
            "congress-bills",
            "threads-ask-ubuntu",
            "threads-math-sx",
            "coauth-DBLP",
        ]
        run("teams_eval", "--fractions", 0.5, 0.2, 0.8, "--sources", *rest)
        run(
            "teams_eval",
            "--fractions",
            0.5,
            0.2,
            0.8,
            "--sources",
            *tags,
            "--solver",
            "minres",
        )
        run("open_eval")
        run("expanded")
    if a.stage in ("comparisons", "all"):
        for name in ["real_training", "fill", "new_groups", "spectrum", "kernels", "messages"]:
            run(name)
    if a.stage in ("citations", "all"):
        run("citation_eval")
        run("citation_check")
    if a.stage in ("timing", "all"):
        run("speed")
        run("speed", "--sources", "coauth-DBLP")
    if a.stage in ("figures", "all"):
        run("plot")
        run("curves")
        run("tables")
        run("summary")


if __name__ == "__main__":
    main()

