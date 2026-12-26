"""Blocking: the step that makes resolution tractable.

Instead of comparing all pairs (quadratic, unrunnable), group records into candidate buckets and
only score pairs inside a bucket. We measure two things, never one: the comparison reduction, and
the candidate recall (the share of true pairs the candidates still contain). A true pair dropped
here can never be recovered downstream, so BLOCKING SETS THE CEILING. Multi-pass blocking (the union
of several keys) is the mitigation: a pair survives if ANY key brings it together.

Pair indices are positional (``iloc``) row numbers, so call on a frame with a 0..n-1 index.
``combinations`` is used only WITHIN a bucket here; the all-pairs baseline lives in the arena.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import pandas as pd

Pair = tuple[int, int]
KeyFunc = Callable[[pd.DataFrame], "pd.Series"]

_SOUNDEX_CODES = {
    **dict.fromkeys("bfpv", "1"),
    **dict.fromkeys("cgjkqsxz", "2"),
    **dict.fromkeys("dt", "3"),
    "l": "4",
    **dict.fromkeys("mn", "5"),
    "r": "6",
}


def soundex(name: str) -> str:
    """Classic American Soundex phonetic code (letter + 3 digits), implemented from scratch.

    It makes names that sound alike share a blocking key, so "Catherine" and "Katherine" can land
    in the same bucket despite different spellings.
    """
    name = "".join(ch for ch in name.lower() if ch.isalpha())
    if not name:
        return "0000"
    first = name[0]
    encoded = [_SOUNDEX_CODES.get(ch, "") for ch in name]
    out = first.upper()
    previous = _SOUNDEX_CODES.get(first, "")
    for code in encoded[1:]:
        if code and code != previous:
            out += code
        previous = code or ""  # a vowel (empty code) resets, so a repeat after it still counts
        if len(out) == 4:
            break
    return (out + "000")[:4]


def key_soundex_last_postcode(df: pd.DataFrame) -> pd.Series:
    """Blocking key: phonetic code of the surname plus the first two postcode digits."""
    return df["n_last_name"].map(soundex) + "|" + df["n_postcode"].str.slice(0, 2)


def key_email_local(df: pd.DataFrame) -> pd.Series:
    """Blocking key: the first five characters of the email local part."""
    return "e|" + df["n_email_local"].str.slice(0, 5)


def key_first_last_initial(df: pd.DataFrame) -> pd.Series:
    """Blocking key: sorted first/last initials plus birth year (order-invariant to name swaps)."""
    initials = [
        "".join(sorted([f[:1], g[:1]]))
        for f, g in zip(df["n_first_name"], df["n_last_name"], strict=True)
    ]
    return pd.Series(initials, index=df.index) + "|" + df["n_dob"].str.slice(0, 4)


BLOCKING_STRATEGIES: dict[str, KeyFunc] = {
    "soundex_last_postcode": key_soundex_last_postcode,
    "email_local": key_email_local,
    "first_last_initial": key_first_last_initial,
}


def candidate_pairs_for_key(keys: pd.Series, max_block: int = 1500) -> set[Pair]:
    """All within-bucket pairs for one key column. Blocks larger than ``max_block`` are skipped."""
    pairs: set[Pair] = set()
    for _, group in keys.groupby(keys):
        positions = [int(p) for p in group.index]
        if len(positions) < 2 or len(positions) > max_block:
            continue
        pairs.update(combinations(sorted(positions), 2))
    return pairs


def generate_candidate_pairs(df: pd.DataFrame, strategies: list[str]) -> set[Pair]:
    """Union the candidate pairs from each named blocking strategy (multi-pass blocking)."""
    df = df.reset_index(drop=True)
    pairs: set[Pair] = set()
    for name in strategies:
        keys = BLOCKING_STRATEGIES[name](df).reset_index(drop=True)
        pairs |= candidate_pairs_for_key(keys)
    return pairs


def sorted_neighbourhood_pairs(sort_key: pd.Series, window: int) -> set[Pair]:
    """Sort records by a key and pair each with its ``window`` nearest neighbours in that order."""
    order = [int(p) for p in sort_key.sort_values(kind="stable").index]
    pairs: set[Pair] = set()
    for start in range(len(order)):
        for offset in range(1, window + 1):
            if start + offset < len(order):
                a, b = order[start], order[start + offset]
                pairs.add((a, b) if a < b else (b, a))
    return pairs


def total_pairs(n_records: int) -> int:
    """The number of pairs an all-pairs comparison would make: n(n-1)/2."""
    return n_records * (n_records - 1) // 2


def reduction_ratio(n_candidates: int, n_records: int) -> float:
    """Fraction of all-pairs comparisons that blocking avoids (higher is better)."""
    full = total_pairs(n_records)
    if full == 0:
        return 0.0
    return 1.0 - n_candidates / full


def pair_completeness(candidate_pairs: set[Pair], true_pairs: set[Pair]) -> float:
    """Candidate recall: the share of true duplicate pairs the candidate set still contains."""
    if not true_pairs:
        return 0.0
    return len(candidate_pairs & true_pairs) / len(true_pairs)
