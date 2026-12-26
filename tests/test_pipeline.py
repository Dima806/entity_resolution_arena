"""The full block-score-cluster pipeline beats exact match on pair F1, measured vs planted truth."""

from __future__ import annotations

import pandas as pd


def test_pipeline_beats_exact_match_on_f1(arena: pd.DataFrame) -> None:
    exact_f1 = arena.loc["exact_match", "f1"]
    pipeline_f1 = arena.loc["full_pipeline", "f1"]
    assert pipeline_f1 > exact_f1 + 0.30


def test_exact_match_has_high_precision_but_low_recall(arena: pd.DataFrame) -> None:
    assert arena.loc["exact_match", "precision"] >= 0.95  # catches only identical emails
    assert arena.loc["exact_match", "recall"] <= 0.40  # and misses most real duplicates


def test_pipeline_recovers_most_duplicates_precisely(arena: pd.DataFrame) -> None:
    assert arena.loc["full_pipeline", "recall"] >= 0.85
    assert arena.loc["full_pipeline", "precision"] >= 0.90
    assert arena.loc["full_pipeline", "f1"] >= 0.88


def test_blocking_makes_the_pipeline_cheaper_than_all_pairs(arena: pd.DataFrame) -> None:
    assert (
        arena.loc["full_pipeline", "pairs_compared"]
        < arena.loc["all_pairs_fuzzy", "pairs_compared"]
    )
    # Blocking should cut the comparisons by at least an order of magnitude.
    assert (
        arena.loc["full_pipeline", "pairs_compared"] * 10
        < arena.loc["all_pairs_fuzzy", "pairs_compared"]
    )
