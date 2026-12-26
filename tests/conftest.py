"""Shared fixtures: a small, fast, fully seeded dataset and its arena results."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import Settings, get_settings
from src.evaluation.comparison import run_arena
from src.generate.corrupt import generate_dataset


@pytest.fixture(scope="session")
def small_settings() -> Settings:
    """The project settings, shrunk to 300 entities so the suite runs in a few seconds."""
    settings = get_settings().model_copy(deep=True)
    settings.population.n_entities = 300
    return settings


@pytest.fixture(scope="session")
def dataset(small_settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The planted ``(entities, records)`` for ``small_settings``."""
    return generate_dataset(small_settings)


@pytest.fixture(scope="session")
def arena(small_settings: Settings, dataset: tuple[pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    """The arena results table for the small dataset."""
    _, records = dataset
    results, _ = run_arena(records, small_settings)
    return results
