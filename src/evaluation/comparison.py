"""The arena: score every method against the planted truth, in one place.

Methods, weakest to strongest:

- exact match          GROUP BY raw email. Near-perfect precision, terrible recall.
- normalization only   exact match after standardizing email and name order. A little more recall.
- all-pairs fuzzy      score every pair with a C-backed library. Accurate, but n(n-1)/2 comparisons.
- full pipeline        normalize -> block -> score candidate pairs -> cluster. Most duplicates, cheaply.

Run as ``python -m src.evaluation.comparison`` (``make resolve``).
"""

from __future__ import annotations

import json
from typing import cast

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import JaroWinkler

from src.config import Settings, get_settings
from src.evaluation.cluster_metrics import pairs_from_clusters
from src.evaluation.pairwise import pair_metrics, true_pairs
from src.generate.corrupt import generate_dataset
from src.resolve.blocking import generate_candidate_pairs, total_pairs
from src.resolve.cluster import connected_components, resolve_entities
from src.resolve.normalize import normalize_records
from src.resolve.pair_score import (
    label_pairs,
    matched_pairs,
    pair_features,
    score_candidate_pairs,
    train_classifier,
)

Pair = tuple[int, int]
RESULT_COLUMNS = [
    "precision",
    "recall",
    "f1",
    "tp",
    "fp",
    "fn",
    "resolved_entities",
    "pairs_compared",
]


def _group_pairs(keys: pd.Series) -> set[Pair]:
    """Within-group positional pairs for an exact grouping key (empty keys are skipped)."""
    keys = keys.reset_index(drop=True)
    pairs: set[Pair] = set()
    for key, group in keys.groupby(keys):
        if key == "" or len(group) < 2:
            continue
        positions = sorted(int(p) for p in group.index)
        pairs.update(
            (positions[a], positions[b])
            for a in range(len(positions))
            for b in range(a + 1, len(positions))
        )
    return pairs


def run_exact_match(df: pd.DataFrame) -> set[Pair]:
    """The reflex: GROUP BY raw email. Catches only records whose email is byte-identical."""
    return _group_pairs(df.reset_index(drop=True)["email"])


def run_normalization_only(df: pd.DataFrame) -> set[Pair]:
    """Exact match after normalization: unifies case, punctuation and swapped name order."""
    norm = normalize_records(df.reset_index(drop=True))
    return _group_pairs(norm["n_email"]) | _group_pairs(norm["n_full_name"])


def _best_vector_threshold(values: np.ndarray, labels: np.ndarray, total_true: int) -> float:
    """Pick the threshold on a flat score vector that maximizes pair F1."""
    best_threshold, best_f1 = 0.9, -1.0
    for t in np.linspace(0.60, 0.98, 20):
        predicted = values >= t
        tp = int((predicted & labels).sum())
        fp = int((predicted & ~labels).sum())
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / total_true if total_true else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1:
            best_threshold, best_f1 = float(t), f1
    return best_threshold


ALL_PAIRS_FIELDS: list[tuple[str, str]] = [
    ("first_name", "n_first_name"),
    ("last_name", "n_last_name"),
    ("email", "n_email"),
    ("phone", "n_phone"),
    ("street", "n_street"),
    ("city", "n_city"),
    ("postcode", "n_postcode"),
    ("dob", "n_dob"),
]


def run_all_pairs_fuzzy(
    df: pd.DataFrame, truth: set[Pair], settings: Settings
) -> tuple[set[Pair], int]:
    """Fuzzy matching over ALL pairs with the same field signals as the pipeline (C-backed).

    This is accurate, because it weighs every field; the catch is the comparison count, n(n-1)/2.
    Blocking gets essentially this accuracy for a tiny fraction of the comparisons.
    """
    norm = normalize_records(df.reset_index(drop=True))
    n = len(norm)
    if n > settings.all_pairs.sample_records:
        print(
            f"note: all-pairs scores {total_pairs(n):,} pairs for {n} records "
            f"(past the {settings.all_pairs.sample_records} guard); this is the quadratic cost the pipeline avoids"
        )
    weights = settings.pair_score.field_weights
    combined = np.zeros((n, n), dtype=np.float32)
    weight_total = 0.0
    for name, col in ALL_PAIRS_FIELDS:
        weight = weights.get(name, 1.0)
        field_values = norm[col].to_list()
        sim = process.cdist(
            field_values,
            field_values,
            scorer=JaroWinkler.normalized_similarity,
            workers=-1,
            dtype=np.float32,
        )
        combined += np.float32(weight) * sim
        weight_total += weight
        del sim
    combined /= weight_total
    upper_i, upper_j = np.triu_indices(n, k=1)
    values = combined[upper_i, upper_j]
    labels = np.fromiter(
        ((int(a), int(b)) in truth for a, b in zip(upper_i, upper_j, strict=True)),
        dtype=bool,
        count=len(values),
    )
    threshold = _best_vector_threshold(values, labels, len(truth))
    keep = values >= threshold
    predicted = {(int(a), int(b)) for a, b in zip(upper_i[keep], upper_j[keep], strict=True)}
    return predicted, total_pairs(n)


def run_full_pipeline(
    df: pd.DataFrame,
    settings: Settings,
    method: str = "rules",
    truth: set[Pair] | None = None,
    threshold: float | None = None,
) -> dict[str, object]:
    """Normalize, block, score candidate pairs, threshold, and cluster into entities."""
    norm = normalize_records(df.reset_index(drop=True))
    candidates = generate_candidate_pairs(norm, settings.blocking.strategies)
    classifier = None
    if method == "classifier":
        if truth is None:
            raise ValueError("the classifier pipeline needs the planted truth for training labels")
        features = pair_features(norm, candidates)
        classifier = train_classifier(features, label_pairs(features.index, truth))
    scores = score_candidate_pairs(
        norm, candidates, settings, method=method, classifier=classifier
    )
    if threshold is None:
        threshold = settings.pair_score.match_threshold if method == "rules" else 0.5
    merged = matched_pairs(scores, threshold)
    resolved = resolve_entities(norm, merged)
    predicted = pairs_from_clusters(resolved["resolved_entity_id"].to_numpy())
    return {
        "predicted_pairs": predicted,
        "candidate_pairs": candidates,
        "matched_pairs": merged,
        "scores": scores,
        "resolved": resolved,
        "threshold": threshold,
    }


def evaluate_predicted(
    df: pd.DataFrame, merge_pairs: set[Pair], truth: set[Pair], pairs_compared: int
) -> dict[str, float]:
    """Cluster a method's merges (transitive closure), then score the resulting pairs and entities.

    Every method is clustered the same way, so the pair metrics compare like with like: a method is
    credited with A-C when it merged A-B and B-C, and charged for the chains that creates.
    """
    labels = connected_components(len(df), merge_pairs)
    clustered = pairs_from_clusters(labels)
    metrics = pair_metrics(clustered, truth)
    metrics["resolved_entities"] = float(len(set(labels.tolist())))
    metrics["pairs_compared"] = float(pairs_compared)
    return metrics


def run_arena(df: pd.DataFrame, settings: Settings) -> tuple[pd.DataFrame, dict[str, object]]:
    """Score exact / normalization / all-pairs / full pipeline against the planted truth."""
    df = df.reset_index(drop=True)
    truth = true_pairs(df)
    rows: dict[str, dict[str, float]] = {}
    rows["exact_match"] = evaluate_predicted(df, run_exact_match(df), truth, 0)
    rows["normalization_only"] = evaluate_predicted(df, run_normalization_only(df), truth, 0)
    all_pairs_pred, all_pairs_compared = run_all_pairs_fuzzy(df, truth, settings)
    rows["all_pairs_fuzzy"] = evaluate_predicted(df, all_pairs_pred, truth, all_pairs_compared)
    pipeline = run_full_pipeline(df, settings, method="rules")
    merged = cast("set[Pair]", pipeline["matched_pairs"])
    candidates = cast("set[Pair]", pipeline["candidate_pairs"])
    rows["full_pipeline"] = evaluate_predicted(df, merged, truth, len(candidates))
    results = pd.DataFrame(rows).T[RESULT_COLUMNS]
    results.index.name = "method"
    artifacts: dict[str, object] = {
        "true_entities": int(df["entity_id"].nunique()),
        "n_records": int(len(df)),
        "true_pairs": int(len(truth)),
        "pipeline": pipeline,
    }
    return results, artifacts


def comparison_counts(sizes: list[int]) -> pd.DataFrame:
    """All-pairs comparison count n(n-1)/2 across table sizes, for the quadratic-wall figure."""
    return pd.DataFrame({"n_records": sizes, "all_pairs": [total_pairs(int(s)) for s in sizes]})


def main() -> None:
    """Generate the data, run the arena, print the table, and save JSON to the tables dir."""
    settings = get_settings()
    _, records = generate_dataset(settings)
    results, artifacts = run_arena(records, settings)

    with pd.option_context("display.width", 160, "display.max_columns", 12):
        print(
            f"\nArena on {artifacts['n_records']} records, {artifacts['true_entities']} true entities, "
            f"{artifacts['true_pairs']} true pairs:\n"
        )
        print(results.round(3).to_string())

    tables_dir = settings.resolved_paths().tables_dir
    tables_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_records": artifacts["n_records"],
        "true_entities": artifacts["true_entities"],
        "true_pairs": artifacts["true_pairs"],
        "methods": results.reset_index().to_dict(orient="records"),
    }
    (tables_dir / "arena_results.json").write_text(json.dumps(payload, indent=2))
    results.to_csv(tables_dir / "arena_results.csv")
    print(f"\nSaved arena_results.json and arena_results.csv to {settings.paths.tables_dir}/")


if __name__ == "__main__":
    main()
