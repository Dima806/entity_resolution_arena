"""Transitive closure yields consistent entities, and the recovered count approaches the truth."""

from __future__ import annotations

import pandas as pd

from src.config import Settings
from src.evaluation.cluster_metrics import entity_count_summary
from src.evaluation.comparison import run_full_pipeline
from src.resolve.cluster import UnionFind, connected_components, resolve_entities


def test_connected_components_is_transitive() -> None:
    labels = connected_components(5, {(0, 1), (1, 2), (3, 4)})
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert labels[0] != labels[3]
    assert len(set(labels.tolist())) == 2


def test_union_find_merges_through_a_bridge() -> None:
    uf = UnionFind(4)
    uf.union(0, 1)
    uf.union(2, 3)
    uf.union(1, 2)
    assert uf.find(0) == uf.find(3)  # A-B, B-C, C-D are one entity
    lonely = UnionFind(3)
    lonely.union(0, 1)
    assert lonely.find(2) != lonely.find(0)


def test_resolve_entities_adds_a_stable_id() -> None:
    df = pd.DataFrame({"entity_id": [0, 0, 1], "first_name": ["a", "b", "c"]})
    out = resolve_entities(df, {(0, 1)})
    assert "resolved_entity_id" in out.columns
    assert out.loc[0, "resolved_entity_id"] == out.loc[1, "resolved_entity_id"]
    assert out.loc[2, "resolved_entity_id"] != out.loc[0, "resolved_entity_id"]


def test_pipeline_clustering_is_consistent_and_recovers_the_count(
    small_settings: Settings, dataset: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    _, records = dataset
    records = records.reset_index(drop=True)
    result = run_full_pipeline(records, small_settings, method="rules")
    resolved = result["resolved"]
    merged = result["matched_pairs"]
    cluster_of = resolved["resolved_entity_id"].to_numpy()

    # Transitive closure: every merged pair ends up in the same resolved cluster.
    assert all(cluster_of[i] == cluster_of[j] for i, j in merged)

    summary = entity_count_summary(resolved)
    true_entities = summary["true_entities"]
    assert 0.85 * true_entities <= summary["resolved_entities"] <= 1.25 * true_entities
