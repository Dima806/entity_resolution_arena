"""Pairwise evaluation against the planted truth.

The ground-truth pair set is every within-entity pair (positional ``iloc`` indices). A method is
judged on how many true duplicate pairs it finds (recall) and how many of its matches are real
(precision). Recall is always relative to ALL true pairs, so a pair dropped by blocking counts as a
miss: that is how the blocking ceiling shows up in the numbers.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

Pair = tuple[int, int]


def true_pairs(df: pd.DataFrame) -> set[Pair]:
    """Every pair of records that truly share an entity (the gold-standard duplicate pairs)."""
    df = df.reset_index(drop=True)
    pairs: set[Pair] = set()
    for _, group in df.groupby("entity_id"):
        positions = sorted(int(p) for p in group.index)
        pairs.update(combinations(positions, 2))
    return pairs


def pair_metrics(predicted: set[Pair], truth: set[Pair]) -> dict[str, float]:
    """Precision, recall, F1 and the raw confusion counts for a set of predicted pairs."""
    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def threshold_sweep(scores: pd.Series, truth: set[Pair], n_steps: int = 101) -> pd.DataFrame:
    """Precision/recall/F1 of the candidate scores across a grid of match thresholds.

    Recall tops out at the candidate recall (blocking's ceiling), because only scored candidate
    pairs can ever be predicted. This is what the threshold dial in the app and NB03 plot.
    """
    thresholds = np.linspace(0.0, 1.0, n_steps)
    labels = np.array([(int(i), int(j)) in truth for i, j in scores.index], dtype=bool)
    values = scores.to_numpy()
    total_true = len(truth)
    rows: list[tuple[float, ...]] = []
    for t in thresholds:
        predicted = values >= t
        tp = int((predicted & labels).sum())
        fp = int((predicted & ~labels).sum())
        fn = total_true - tp
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / total_true if total_true else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append((float(t), precision, recall, f1, float(tp), float(fp), float(fn)))
    columns = pd.Index(["threshold", "precision", "recall", "f1", "tp", "fp", "fn"])
    return pd.DataFrame(rows, columns=columns)


def best_threshold(scores: pd.Series, truth: set[Pair]) -> tuple[float, float]:
    """Return the ``(threshold, f1)`` that maximizes pair F1 over the sweep."""
    sweep = threshold_sweep(scores, truth)
    best = sweep.loc[sweep["f1"].idxmax()]
    return float(best["threshold"]), float(best["f1"])
