"""Historical rosters and later activity. Use distinct groups exactly as observed.

Cache is local and never packaged. Only aggregate metrics may be shared.
"""

from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

SOURCES = [
    "contact-high-school",
    "contact-primary-school",
    "email-Enron",
    "email-Eu",
    "tags-ask-ubuntu",
    "tags-math-sx",
    "threads-ask-ubuntu",
    "threads-math-sx",
    "congress-bills",
    "coauth-DBLP",
]


def load_triples(root, d):
    def get(k):
        return np.fromstring(
            (Path(root) / d / (d + "-" + k + ".txt")).read_text("ascii"),
            sep=" ",
            dtype=np.int64,
        )

    t, s, v = map(get, ["times", "nverts", "simplices"])
    assert len(t) == len(s) and s.sum() == len(v)
    idx = np.flatnonzero(s == 3)
    z = np.sort(v[(s.cumsum() - s)[idx, None] + np.arange(3)], axis=1)
    valid = (np.diff(z, axis=1) > 0).all(axis=1)
    return t[idx[valid]], z[valid]


def incidence(z):
    base = np.int64(z.max() + 1)
    q = base * z[:, [0, 0, 1]] + z[:, [1, 2, 2]]
    idx, inv = np.unique(q.ravel(), return_inverse=True)
    rows = np.column_stack((idx // base, idx % base))
    C = sp.csc_matrix(
        (np.ones(len(inv)), inv, np.arange(0, len(inv) + 1, 3)), shape=(len(rows), len(z))
    ).tocsr()
    return rows, C


def components(C):
    Z = sp.bmat([[None, C], [C.T, None]], format="csr")
    k, l = connected_components(Z, directed=False)
    return k, l[: C.shape[0]], l[C.shape[0] :]


def unique_support(C):
    # A sparse row signature. Identical rows are exactly indistinguishable edges.
    buckets = {}
    key = np.empty(C.shape[0], dtype=np.int64)
    for i in range(len(key)):
        sig = C.indices[C.indptr[i] : C.indptr[i + 1]].tobytes()
        key[i] = buckets.setdefault(sig, len(buckets))
    return key


def lex_keys(z, n):
    # Use sorted row keys, with no integer overflow for large catalogs.
    x = np.ascontiguousarray(z.astype(np.int64))
    return x.view(np.dtype([("a", "<i8"), ("b", "<i8"), ("c", "<i8")])).ravel()


def make(root, d):
    t, w = load_triples(root, d)
    cut = np.median(t)
    hist = t < cut
    z, old, counts = np.unique(w[hist], return_inverse=True, return_counts=True, axis=0)
    edges, C = incidence(z)
    k, l, g = components(C)
    ids = unique_support(C)
    v = w[~hist]
    loc = np.searchsorted(lex_keys(z, 3), lex_keys(v, 3))
    loc = np.minimum(loc, len(z) - 1)
    same = (v == z[loc]).all(axis=1)
    future = np.bincount(loc[same], minlength=len(z))
    closed = C @ future
    full = closed.copy()
    novel = v[~same]
    base = np.int64(w.max() + 1)
    keys = base * edges[:, 0] + edges[:, 1]
    assert (keys[:-1] < keys[1:]).all()
    for a, b in ((0, 1), (0, 2), (1, 2)):
        pairs = base * novel[:, a] + novel[:, b]
        pos = np.searchsorted(keys, pairs)
        pos = np.minimum(pos, len(keys) - 1)
        full += np.bincount(pos[keys[pos] == pairs], minlength=len(keys))
    # Early-only information. Endpoints are ordered by aggregate historical activity in features.
    E = len(edges)
    rec = np.zeros(len(z))
    t0 = t[hist].min()
    np.maximum.at(rec, old.ravel(), (t[hist] - t0) / max(1, cut - t0))
    recent = np.bincount(old.ravel()[t[hist] >= np.median(t[hist])], minlength=len(z))
    a, b = np.unique(edges, return_inverse=True)[1].reshape(E, 2).T
    h = C @ counts
    node_degree = np.bincount(np.r_[a, b])
    node_count = np.bincount(np.r_[a, b], np.r_[h, h])
    dvec = np.diff(C.indptr)
    last = np.maximum.reduceat(rec[C.indices], C.indptr[:-1])
    features = np.column_stack(
        [
            h,
            C @ recent,
            dvec,
            last,
            np.minimum(node_degree[a], node_degree[b]),
            np.maximum(node_degree[a], node_degree[b]),
            np.minimum(node_count[a], node_count[b]),
            np.maximum(node_count[a], node_count[b]),
        ]
    )
    return dict(
        t0=t0,
        cut=cut,
        n_trip=len(t),
        nearly=hist.sum(),
        nreturn=same.sum(),
        inp=features,
        indptr=C.indptr,
        indices=C.indices,
        ncol=C.shape[1],
        ids=ids,
        edge0=a,
        edge1=b,
        w=future,
        prev=counts,
        y=closed,
        open_y=full,
        comp=l,
    )


def load(d, path="cache"):
    with np.load(Path(path) / (d + ".npz"), allow_pickle=False) as disk:
        data = dict(disk)
    idx, ptr = data.pop("indices"), data.pop("indptr")
    data["C"] = sp.csr_matrix(
        (np.ones(len(idx)), idx, ptr), shape=(len(ptr) - 1, int(data["ncol"]))
    )
    return data


def masks(d, data, scheme="group", frac=0.5, reps=5):
    ids = data["ids"] if scheme == "group" else np.arange(len(data["ids"]))
    n = ids.max() + 1
    for seed in range(reps):
        rng = np.random.default_rng(
            (741000 if scheme == "group" else 742000) + 100 * SOURCES.index(d) + seed
        )
        lab = np.zeros(n, bool)
        lab[rng.permutation(n)[: int(frac * n)]] = True
        yield lab[ids]


def save(root, d, force=False):
    path = Path("cache") / (d + ".npz")
    if path.exists() and not force:
        return
    path.parent.mkdir(exist_ok=True)
    data = make(root, d)
    np.savez(path, **data)
    print(
        d,
        "pairs",
        len(data["ids"]),
        "early triples",
        data["ncol"],
        "return events",
        data["nreturn"],
        "active pairs",
        np.count_nonzero(data["y"]),
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("."))
    p.add_argument("--sources", nargs="+", default=SOURCES)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for d in args.sources:
            save(args.data, d, args.force)
