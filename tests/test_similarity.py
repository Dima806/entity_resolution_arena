"""The from-scratch string similarities match a reference implementation (rapidfuzz)."""

from __future__ import annotations

import math

from rapidfuzz.distance import Jaro as RapidJaro
from rapidfuzz.distance import JaroWinkler as RapidJaroWinkler
from rapidfuzz.distance import Levenshtein as RapidLevenshtein

from src.resolve.similarity import (
    date_similarity,
    jaccard,
    jaro,
    jaro_winkler,
    levenshtein_distance,
    levenshtein_similarity,
)

WORD_PAIRS = [
    ("robert", "rupert"),
    ("martha", "marhta"),
    ("dwayne", "duane"),
    ("dixon", "dickson"),
    ("katherine", "catherine"),
    ("smith", "smyth"),
    ("jones", "jones"),
    ("abc", "abcd"),
    ("maple street", "maple st"),
    ("", "something"),
]


def test_levenshtein_matches_rapidfuzz() -> None:
    for a, b in WORD_PAIRS:
        assert levenshtein_distance(a, b) == RapidLevenshtein.distance(a, b)


def test_jaro_matches_rapidfuzz() -> None:
    for a, b in WORD_PAIRS:
        if not a or not b:
            continue
        assert math.isclose(jaro(a, b), RapidJaro.similarity(a, b), abs_tol=1e-9)


def test_jaro_winkler_matches_rapidfuzz() -> None:
    for a, b in WORD_PAIRS:
        if not a or not b:
            continue
        assert math.isclose(jaro_winkler(a, b), RapidJaroWinkler.similarity(a, b), abs_tol=1e-9)


def test_similarity_edge_cases() -> None:
    assert levenshtein_similarity("abc", "abc") == 1.0
    assert math.isnan(levenshtein_similarity("", ""))
    assert math.isnan(jaro_winkler("", ""))
    assert jaccard("a b c", "b c d") == 0.5
    assert date_similarity("2000-01-01", "2000-01-01") == 1.0
    assert math.isnan(date_similarity("2000-01-01", ""))
    assert 0.0 < date_similarity("2000-01-01", "2000-01-10") < 1.0
