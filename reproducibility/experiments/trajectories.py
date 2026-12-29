"""Nonlinear multi-step test on a single geometry. A lower bound, not a global optimizer."""

from width import strip, readout, tangent, basis, audit
from topontk.learning import make_readout
import numpy as np, csv, argparse
from pathlib import Path
from threadpoolctl import threadpool_limits


def trajectory(V, W, a, y, observed, steps, eta=1.0):
    # Full-batch ordinary gradient descent on all neuron parameters, no linearization.
    n, m = W.shape
    mask = np.zeros(n, bool)
    mask[observed] = True
    S = np.sqrt(m)
    R = V / S
    out0 = R @ (np.maximum(0, W) @ a)
    delta = 0.0
    pred = np.zeros(n)
    path = [pred]
    sse = np.sum(y[~mask] ** 2)
    sse0 = sse
    gap = 0.0
    for t in range(steps):
        z = eta * (R.T @ ((y - pred) * mask))
        Wa = W + (z[:, None] * a) * (W > 0)
        a = a + np.maximum(0, W).T @ z
        W = Wa
        pred = R @ (np.maximum(0, W) @ a) - out0
        path.append(pred)
        e = float(np.sum((pred - y)[~mask] ** 2))
        delta = max(delta, e - sse)
        gap = max(gap, e - sse0)
        sse = e
    return delta, gap, np.array(path)


def run(reps, widths, steps):
    C = strip(3)
    U = basis(C)
    n = len(C)
    V = readout(C, flat=True)
    i = np.array([0, 1, 4])
    frame = make_readout(C, i)
    assert (frame.measured_only, frame.hidden_only, frame.mixed) == (1, 1, 1)
    models = {
        "full": V,
        "visible": frame.filter(V),
        "mixed": frame.filter(V, mixed_only=True),
    }
    for r in range(reps):
        rng = np.random.default_rng(710300 + r)
        sample = rng.standard_normal((max(widths), n + 1))
        trials = rng.standard_normal((3, U.shape[1]))
        y_random = trials / np.linalg.norm(trials, axis=1, keepdims=True) @ U.T
        for m in widths:
            W, a = sample[:m, :-1].T, sample[:m, -1]
            for name, B in models.items():
                K = tangent(B, W, a)
                result = audit(C, i, K)
                y = result.witness
                if y[np.argmax(np.abs(y))] < 0:
                    y = -y
                harm = []
                excess = []
                deviation = []
                for t, y0 in enumerate(np.vstack([y, y_random])):
                    e, z, path = trajectory(B, W, a, y0, i, steps)
                    if t == 1:
                        if name == "full":
                            observed = path[:, i]
                        if name == "visible":
                            assert np.allclose(path[:, i], observed, atol=1e-10, rtol=1e-10)
                    # Record roundoff-level discrepancies separately.
                    harm.append(e)
                    excess.append(z)
                    if name in ("visible", "mixed"):
                        actual = np.sum(
                            (path[:, frame.query] - y0[frame.query]) ** 2, axis=1
                        )
                        predicted = np.array(
                            [2 * frame.loss_gradient(h[i], y0[i])[0] for h in path]
                        )
                        deviation.append(np.ptp(actual - predicted))
                yield dict(
                    rep=r,
                    m=m,
                    mode=name,
                    tangent=result.harm,
                    harm=max(harm),
                    excess=max(excess),
                    random=max(harm[1:]),
                    harmful=int(max(harm) > 1e-11),
                    norm=np.linalg.norm(K, 2),
                    score_mismatch=max(deviation, default=0.0),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("evidence/trajectories.csv"))
    p.add_argument("--reps", type=int, default=256)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument(
        "--widths", type=int, nargs="+", default=[16, 64, 256, 1024, 4096, 16384]
    )
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), args.out.open("w", newline="") as f:
        writer = None
        for row in run(args.reps, args.widths, args.steps):
            if writer is None:
                writer = csv.DictWriter(f, row.keys())
                writer.writeheader()
            writer.writerow(row)
            if (
                row["m"] == args.widths[-1]
                and row["mode"] == "mixed"
                and row["rep"] % 16 == 0
            ):
                f.flush()
                print("Completed replicate", row["rep"], flush=True)
