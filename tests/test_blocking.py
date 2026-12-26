"""Blocking cuts comparisons sharply while keeping the true pairs (candidate recall)."""

from __future__ import annotations

import pandas as pd

from src.config import Settings
from src.resolve.blocking import (
    generate_candidate_pairs,
    pair_completeness,
    reduction_ratio,
    sorted_neighbourhood_pairs,
    soundex,
    total_pairs,
)
from src.resolve.normalize import normalize_records


def test_soundex_matches_classic_values() -> None:
    assert soundex("Robert") == "R163"
    assert soundex("Rupert") == "R163"
    assert soundex("Smith") == "S530"
    assert soundex("Smyth") == "S530"
    assert soundex("Tymczak") == "T522"
    assert soundex("") == "0000"


def test_blocking_keeps_true_pairs_and_cuts_comparisons(
    small_settings: Settings, dataset: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    _, records = dataset
    records = records.reset_index(drop=True)
    norm = normalize_records(records)
    from src.evaluation.pairwise import true_pairs

    candidates = generate_candidate_pairs(norm, small_settings.blocking.strategies)
    truth = true_pairs(records)

    assert pair_completeness(candidates, truth) >= 0.85  # blocking keeps most true pairs
    assert reduction_ratio(len(candidates), len(records)) >= 0.95  # and avoids most comparisons
    assert len(candidates) < total_pairs(len(records))  # never all-pairs


def test_sorted_neighbourhood_window_is_bounded(
    dataset: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, records = dataset
    norm = normalize_records(records.reset_index(drop=True))
    pairs = sorted_neighbourhood_pairs(norm["n_last_name"], window=3)
    assert len(pairs) <= 3 * len(norm)
