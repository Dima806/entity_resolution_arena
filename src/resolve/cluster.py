"""Clustering: turn pairwise matches into entities via transitive closure.

Matching is pairwise, but an entity is a cluster. If A matches B and B matches C, then A, B and C are
one entity, even if A and C were never scored or scored low. Merging pair by pair is order-dependent
and inconsistent; connected components over the matched pairs gives one consistent answer and makes
transitivity hold. Each resulting component gets a stable ``resolved_entity_id`` for downstream joins.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Pair = tuple[int, int]


class UnionFind:
    """Disjoint-set forest with path compression and union by rank (built from scratch)."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def connected_components(n_records: int, matched_pairs: set[Pair]) -> np.ndarray:
    """Label each record 0..k-1 by its connected component under the matched pairs."""
    uf = UnionFind(n_records)
    for a, b in matched_pairs:
        uf.union(a, b)
    roots = np.array([uf.find(i) for i in range(n_records)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(int)


def resolve_entities(df: pd.DataFrame, matched_pairs: set[Pair]) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``resolved_entity_id`` from the transitive closure of matches."""
    out = df.reset_index(drop=True).copy()
    out["resolved_entity_id"] = connected_components(len(out), matched_pairs)
    return out
