"""Fixed targets before initialization. Test the nonlinear one-step limit law."""

from width import strip, readout, network_step, tangent
import argparse, csv
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from threadpoolctl import threadpool_limits


def cross_variance(p, q):
    """Variance of p' [relu(w)relu(w)' + a^2 diag(w>0)] q for one neuron."""
    mu = 1.0 / np.sqrt(2 * np.pi)
    v = 0.5 - mu**2
    m3 = 0.5 * mu + 2 * mu**3
    m4 = 1.5 - 5 * mu**2 - 3 * mu**4
    a, b = mu * p.sum(), mu * q.sum()
    c = p * q
    d = c.sum()
    fourth = (
        a * a * b * b
        + v * (a * a * (q @ q) + b * b * (p @ p) + 4 * a * b * d)
        + 2 * m3 * (a * (p @ (q**2)) + b * (q @ (p**2)))
        + v * v * ((p @ p) * (q @ q) + 2 * d * d)
        + (m4 - 3 * v * v) * (c @ c)
    )
    cross = (
        0.5 * d * (a * b + v * d)
        + 0.5 * mu * (c @ (a * q + b * p))
        + (0.25 - mu**2) * (c @ c)
    )
    return fourth + 2 * cross + 0.75 * (d * d + c @ c) - (a * b + (v + 0.5) * d) ** 2


def predicted():
    C = strip(3)
    V = readout(C, flat=True)
    u = C[:, 0] / np.sqrt(3.0)
    v = C[:, 2] / np.sqrt(3.0)
    p, q = V.T @ v, V.T @ u
    std = np.sqrt(cross_variance(p, q))
    rho = 1 / (2 * np.pi)
    avg = rho * (p @ (q * np.abs(q))) / np.sqrt(2)
    gate = -0.5 * rho * (q @ (q * np.abs(q)))
    return dict(
        mean=avg,
        std=std,
        gate=gate,
        prob=ndtr(avg / std),
        positive=std * np.exp(-0.5 * (avg / std) ** 2) / np.sqrt(2 * np.pi)
        + avg * ndtr(avg / std),
    )


def fixed_trials(reps, widths):
    C = strip(3)
    u, v = C[:, 0] / np.sqrt(3.0), C[:, 2] / np.sqrt(3.0)
    j = np.flatnonzero(u == 0)
    cases = [
        ("full", readout(C, flat=True), (u + v) / np.sqrt(2)),
        ("left_middle", readout(C[:, :2], flat=True), u),
    ]
    for rep in range(reps):
        sample = np.random.default_rng(rep + 63551).standard_normal((max(widths), 8))
        for m in widths:
            W, a = sample[:m, :-1].T, sample[:m, -1]
            for key, V, y in cases:
                h = y.copy()
                h[j] = 0
                K = tangent(V, W, a)
                actual = network_step(V, W, a, h)
                delta = float(np.sum((y[j] - actual[j]) ** 2) - np.sum(y[j] ** 2))
                linear = float(np.sum((y[j] - (K @ h)[j]) ** 2) - np.sum(y[j] ** 2))
                yield dict(
                    case=key,
                    m=m,
                    rep=rep,
                    increase=delta,
                    linear=linear,
                    harmful=int(delta > 1e-13),
                    scaled=delta * (np.sqrt(m) if key == "full" else m),
                    positive=max(0.0, delta),
                    gate=np.sqrt(m) * float(u @ (actual - K @ h)),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=4096)
    args = p.parse_args()
    Path("evidence").mkdir(exist_ok=True)
    with threadpool_limits(limits=1), Path("evidence/fixed.csv").open("w", newline="") as f:
        print(predicted(), flush=True)
        writer = None
        for row in fixed_trials(args.reps, [64, 256, 1024, 4096, 16384]):
            if writer is None:
                writer = csv.DictWriter(f, row.keys())
                writer.writeheader()
            writer.writerow(row)
            if row["m"] == 16384 and row["case"] == "left_middle" and row["rep"] % 512 == 0:
                print("trial", row["rep"], flush=True)
                f.flush()
