"""The generator plants truth: every record maps to a true entity and corruptions are labelled."""

from __future__ import annotations

from math import comb

import pandas as pd

from src.config import Settings
from src.evaluation.pairwise import true_pairs
from src.generate.corrupt import generate_dataset


def test_every_record_maps_to_a_true_entity(dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    entities, records = dataset
    assert set(records["entity_id"]).issubset(set(entities["entity_id"]))
    assert records["entity_id"].notna().all()


def test_duplicates_inflate_the_record_count(dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    entities, records = dataset
    assert len(records) > len(entities)


def test_corruptions_are_labelled(dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    _, records = dataset
    # The label and the tag string agree, and both corrupted and clean records exist.
    assert (records["is_corrupted"] == (records["corruptions"] != "")).all()
    assert records["is_corrupted"].any()
    assert (~records["is_corrupted"]).any()


def test_true_pairs_are_exactly_within_entity_pairs(
    dataset: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, records = dataset
    records = records.reset_index(drop=True)
    pairs = true_pairs(records)
    expected = sum(comb(int(k), 2) for k in records.groupby("entity_id").size())
    assert len(pairs) == expected
    entity_of = records["entity_id"].to_numpy()
    assert all(entity_of[i] == entity_of[j] for i, j in pairs)


def test_generation_is_deterministic(small_settings: Settings) -> None:
    entities_a, records_a = generate_dataset(small_settings)
    entities_b, records_b = generate_dataset(small_settings)
    assert records_a.equals(records_b)
    assert entities_a.equals(entities_b)
