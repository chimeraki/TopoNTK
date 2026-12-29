"""Train two finite networks with identical initializations, masks and priors."""

from time import perf_counter
import argparse, csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from prepare import SOURCES, load, masks
from teams_eval import predictors, sse
from topontk.sparse import SparseProjector, SparseReadout, inv_sqrt_moment

SMALL = [SOURCES[i] for i in (0, 1, 2, 3, 8)]


def trajectory(P, R, i, h, f0, W, a, steps, criterion):
    # Here h is the vector of observed labels. No withheld labels or scores.
    tic = perf_counter()
    root = np.sqrt(len(a))

    def fun(W, a):
        return np.maximum(W, 0) @ a / root

    def loss(pred):
        if criterion == "train":
            err = pred[i] - h
            return 0.5 * float(err @ err), err
        value, grad = R.loss_gradient(pred[i], h)
        if criterion == "sum":
            diff = pred[i] - h
            return value + 0.5 * float(diff @ diff), grad + diff
        return value, grad

    start = fun(W, a)
    f = f0
    value, grad = loss(f)
    models = [f]
    goals = [value]
    rates = [0.0]
    step = 1.0
    trials = 0
    for t in range(steps):
        if value < 1.0e-20:
            models.append(f)
            goals.append(value)
            rates.append(0.0)
            continue
        g = np.zeros(len(i))
        g[i] = grad
        z = inv_sqrt_moment(P(g)) / root
        da = np.maximum(W, 0).T @ z
        dW = (W > 0) * (z[:, None] * a)
        size = float(da @ da + dW.ravel() @ dW.ravel())
        # Same backtracking rule, new weights and output weights updated together.
        for _ in range(60):
            trials += 1
            W1 = W - step * dW
            a1 = a - step * da
            f1 = f0 + P(inv_sqrt_moment(fun(W1, a1) - start))
            v1, g1 = loss(f1)
            if v1 <= value - 1.0e-4 * step * size + 1.0e-14 * max(1.0, value):
                break
            step *= 0.5
        else:
            raise RuntimeError("line search failed")
        f, W, a, value, grad = f1, W1, a1, v1, g1
        models.append(f)
        goals.append(value)
        rates.append(step)
        step = min(2.0, step * 1.4)
    return np.stack(models), np.array(goals), np.array(rates), trials, perf_counter() - tic


def train(C, i, h, g, width, steps, seed):
    start = perf_counter()
    P = SparseProjector(C)
    R = SparseReadout(C, i)
    setup = perf_counter() - start
    # A common rescaling is computed only on observed labels.
    scale = max(1.0, np.sqrt(np.mean(h**2)))
    h, g = h / scale, g / scale
    full = np.empty(len(i))
    full[i], full[~i] = h, g
    f0 = P(full)
    target = R.predict(h, g)
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((len(i), width))
    a = rng.standard_normal(width)
    data = {}
    for k in ("train", "query"):
        series, obj, rates, trials, elapsed = trajectory(P, R, i, h, f0, W, a, steps, k)
        preds = np.array([R.predict(f[i], g) for f in series])
        scores = np.array([2 * R.loss_gradient(f[i], h)[0] for f in series])
        assert np.max(
            np.abs(scores - np.sum((preds - target) ** 2, axis=1))
        ) < 1.0e-5 * max(1.0, np.dot(h, h))
        if k == "query":
            np.testing.assert_allclose(obj * 2, scores, atol=1.0e-8)
        data[k] = (series * scale, preds * scale, scores * scale**2, rates, trials, elapsed)
    # A projected kernel step has the same limit as direct correction.
    f = f0
    seq = [f]
    for _ in range(steps):
        z = f.copy()
        z[i] = h
        f = P(z)
        seq.append(f)
    return data, np.stack(seq) * scale, target * scale, setup


def run(d, outpath, width, steps, reps):
    data = load(d)
    rows = []
    for r, i in enumerate(masks(d, data, reps=reps)):
        h = data["y"][i]
        g = predictors(data["inp"], i, h)["tree"]
        sims, flat, opt, secs = train(
            data["C"], i, h, g, width, steps, 92100 + 100 * SOURCES.index(d) + r
        )
        z = data["y"][~i]
        base = sse(z, opt)
        for k, (seq, preds, scores, rates, trials, elapsed) in sims.items():
            block = []
            for t, (f, p, v, rate, fx) in enumerate(zip(seq, preds, scores, rates, flat)):
                raw = sse(z, f[~i])
                dep = sse(z, p)
                row = dict(
                    source=d,
                    rep=r,
                    objective=k,
                    t=t,
                    n=len(z),
                    width=width,
                    step=rate,
                    variable=v,
                    train=sse(h, f[i]),
                    tree=sse(z, g),
                    raw=raw,
                    deployed=dep,
                    optimum=base,
                    flat=sse(z, fx[~i]),
                    mismatch=abs(dep - base - v),
                    trials=trials,
                    fit_s=elapsed,
                    setup_s=secs,
                )
                if row["mismatch"] > 2e-6 * max(np.dot(z, z), 1.0):
                    raise RuntimeError("score mismatch")
                block.append(row)
            print(
                d,
                r,
                k,
                "before",
                round(block[0]["deployed"], 4),
                "after",
                round(dep, 4),
                "optimum",
                round(base, 4),
                "excess",
                round(scores[0], 4),
                round(scores[-1], 6),
                "time",
                round(elapsed, 4),
                "evals",
                trials,
                flush=True,
            )
            rows.extend(block)
        with outpath.open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, default=Path("evidence/neural"))
    a.add_argument("--sources", nargs="+", default=SMALL)
    a.add_argument("--width", type=int, default=128)
    a.add_argument("--steps", type=int, default=50)
    a.add_argument("--reps", type=int, default=5)
    a.add_argument("--resume", action="store_true")
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        for d in args.sources:
            fp = args.out / (d + ".csv")
            if (
                args.resume
                and fp.exists()
                and len(fp.read_text().splitlines()) == 2 * args.reps * (args.steps + 1) + 1
            ):
                continue
            run(d, fp, args.width, args.steps, args.reps)
