"""Exploratory neural priors. Train under random masks of the given labels."""

import argparse, csv
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from prepare import load, masks, SOURCES
from real_training import SMALL
from teams_eval import correct, sse


def tensor(A):
    q = A.tocoo()
    return torch.sparse_coo_tensor(
        np.stack((q.row, q.col)),
        torch.from_numpy(q.data).float(),
        q.shape,
        check_invariants=True,
    ).coalesce()


class MeanNeighbors:
    """Pair-to-pair messages via common vertices (or common teams) excluding self."""

    def __init__(self, A):
        d = np.asarray(A.sum(1)).ravel()
        n = A @ np.asarray(A.sum(0)).ravel() - d
        self.deg = torch.from_numpy(d[:, None]).float()
        self.inv = torch.from_numpy(1 / np.maximum(n[:, None], 1.0)).float()
        self.A = tensor(A)
        self.T = tensor(A.T)

    def __call__(self, h):
        return (self.A @ (self.T @ h) - self.deg * h) * self.inv


class Estimator(nn.Module):
    def __init__(self, width, inputs, ops):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear((len(ops) + 1) * d, width) for d in (inputs, width)]
        )
        self.out = nn.Linear(width, 1)
        self.ops = ops

    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(torch.cat([x] + [op(x) for op in self.ops], dim=1)))
        return self.out(x).flatten()


def estimate(X, ops, i, y, ids, seed, epochs, width):
    # Every prediction in training uses only context rows disjoint from the loss mask.
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x = np.log1p(X)
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1.0e-6)
    inputs = torch.zeros((len(x), x.shape[1] + 2))
    inputs[:, :-2] = torch.from_numpy(x).float()
    scale = np.sqrt(np.mean(y * y))
    if scale == 0:
        return np.zeros((~i).sum())
    train = np.unique(ids[i])
    ctx = np.zeros(len(i))
    ctx[i] = y / scale
    h = torch.from_numpy(ctx).float()
    model = Estimator(width, inputs.shape[1], ops)
    opt = torch.optim.AdamW(model.parameters(), lr=0.009, weight_decay=0.001)
    for _ in range(epochs):
        seen = np.zeros(ids.max() + 1, dtype=bool)
        seen[rng.permutation(train)[: len(train) // 2]] = True
        ck = torch.from_numpy(seen[ids] & i)
        fit = torch.from_numpy((~seen[ids]) & i)
        inputs[:, -2] = h * ck
        inputs[:, -1] = ck
        out = model(inputs)
        opt.zero_grad()
        loss = (out[fit] - h[fit]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    inputs[:, -2] = h
    inputs[:, -1] = torch.from_numpy(i)
    with torch.no_grad():
        return scale * model(inputs)[~i].clamp_min(0.0).numpy().astype(float)


def inc(data):
    u, v = data["edge0"], data["edge1"]
    pairs = np.column_stack((u, v))
    A = sp.csr_matrix(
        (np.ones(pairs.size), (np.repeat(np.arange(len(u)), 2), pairs.ravel()))
    )
    return A


def run(d, outfile, reps, width, epochs, seeds):
    data = load(d)
    E = inc(data)
    C = data["C"]
    G, F = MeanNeighbors(E), MeanNeighbors(C)
    rows = []
    for rep, i in enumerate(masks(d, data, reps=reps)):
        y = data["y"][i]
        for kind, ops in [("vertex", [G]), ("vertex_team", [G, F])]:
            tic = perf_counter()
            priors = np.stack(
                [
                    estimate(
                        data["inp"],
                        ops,
                        i,
                        y,
                        data["ids"],
                        43400 + 100 * SOURCES.index(d) + 10 * rep + r,
                        epochs,
                        width,
                    )
                    for r in range(seeds)
                ]
            )
            prior = priors.mean(axis=0)
            fit = perf_counter() - tic
            p = correct(C, i, y, prior)
            q = correct(C, i, y, prior, nonnegative=True)
            z = data["y"][~i]
            row = dict(
                source=d,
                rep=rep,
                kind=kind,
                width=width,
                epochs=epochs,
                seeds=seeds,
                n=len(z),
                zero=float(z @ z),
                initial=sse(z, prior),
                raw=sse(z, p.prediction),
                deleted=sse(z, q.prediction),
                raw_gain=p.squared_change,
                deleted_gain=q.squared_change,
                time=fit,
            )
            for a in ("raw", "deleted"):
                assert abs(row["initial"] - row[a] - row[a + "_gain"]) < 2.0e-6 * max(
                    1.0, z @ z
                )
            rows.append(row)
            print(
                d,
                rep,
                kind,
                round(fit, 2),
                *(round(row[k] / max(1, z @ z), 4) for k in ["initial", "raw", "deleted"]),
                flush=True,
            )
            with outfile.open("w", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys())
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, default=Path("evidence/messages"))
    a.add_argument("--sources", nargs="+", default=SMALL)
    a.add_argument("--reps", type=int, default=5)
    a.add_argument("--epochs", type=int, default=150)
    a.add_argument("--width", type=int, default=32)
    a.add_argument("--seeds", type=int, default=2)
    a.add_argument("--resume", action="store_true")
    args = a.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        for d in args.sources:
            path = args.out / (d + ".csv")
            if (
                args.resume
                and path.exists()
                and len(path.read_text().splitlines()) == 2 * args.reps + 1
            ):
                continue
            run(d, path, args.reps, args.width, args.epochs, args.seeds)
