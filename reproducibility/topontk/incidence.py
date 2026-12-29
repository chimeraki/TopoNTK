"""Simple construction of a sparse edge-by-triangle matrix."""

from itertools import combinations
import numpy as np
import scipy.sparse as sp


def from_triangles(triangles, *, signed=False, extra_edges=()):
    """Build a matrix C and the corresponding ordered edge list.

    Each triangle names three distinct, comparable vertex IDs. Repeated
    triangles are collapsed, with columns in first-occurrence order. Use
    signed=True for oriented boundaries. Edges point from smaller to larger
    ID, and triangles have the orientation of their sorted vertices.
    Extra edges produce zero rows unless also present in a triangle.
    """

    def vertices(x, n):
        z = tuple(sorted(x))
        if len(z) != n or len(set(z)) != n:
            raise ValueError(f"Expected {n} distinct vertices")
        return z

    groups = list(dict.fromkeys(vertices(g, 3) for g in triangles))
    if not groups:
        raise ValueError("Supply at least one triangle")
    edges = {vertices(e, 2) for e in extra_edges}
    for g in groups:
        edges.update(combinations(g, 2))
    rows = sorted(edges)
    key = {e: k for k, e in enumerate(rows)}
    indices = [key[e] for g in groups for e in combinations(g, 2)]
    values = np.tile([1.0, -1.0 if signed else 1.0, 1.0], len(groups))
    F = sp.csc_matrix(
        (values, indices, 3 * np.arange(len(groups) + 1)), shape=(len(rows), len(groups))
    )
    return F.tocsr(), rows
