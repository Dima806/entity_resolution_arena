"""Cluster-level evaluation: the recovered entity count and cluster quality vs the planted truth.

Resolution outputs clusters, not pairs, so the headline number is how many entities you recover
versus how many there really are. Exact match leaves the count badly inflated; the pipeline collapses
it back toward the truth.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure

Pair = tuple[int, int]


def entity_count_summary(
    df: pd.DataFrame, cluster_col: str = "resolved_entity_id"
) -> dict[str, float]:
    """True vs recovered entity counts and the inflation factor of the recovered set."""
    true_entities = int(df["entity_id"].nunique())
    resolved_entities = int(df[cluster_col].nunique())
    return {
        "n_records": int(len(df)),
        "true_entities": true_entities,
        "resolved_entities": resolved_entities,
        "inflation_vs_true": resolved_entities / true_entities if true_entities else float("nan"),
    }


def pairs_from_clusters(labels: np.ndarray) -> set[Pair]:
    """All within-cluster record pairs for a label vector (the transitive-closure pair set)."""
    frame = pd.DataFrame({"label": labels})
    pairs: set[Pair] = set()
    for _, group in frame.groupby("label"):
        positions = sorted(int(p) for p in group.index)
        if len(positions) > 1:
            pairs.update(combinations(positions, 2))
    return pairs


def cluster_quality(true_labels: np.ndarray, predicted_labels: np.ndarray) -> dict[str, float]:
    """Homogeneity, completeness, V-measure and adjusted Rand index of the clustering."""
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(
        true_labels, predicted_labels
    )
    return {
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "v_measure": float(v_measure),
        "adjusted_rand": float(adjusted_rand_score(true_labels, predicted_labels)),
    }
