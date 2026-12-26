"""String, token, and date similarity, implemented from scratch.

These are the weak signals the pairwise scorer weighs. Each is a pure function of two strings and
returns a similarity in ``[0, 1]`` (or ``nan`` when a field is missing on either side, so the scorer
can skip it rather than count it as disagreement). ``tests/test_similarity.py`` checks the string
measures against rapidfuzz; rapidfuzz is a cross-check, never the implementation here.
"""

from __future__ import annotations

import math
from datetime import date


def levenshtein_distance(a: str, b: str) -> int:
    """Minimum single-character edits (insert, delete, substitute) to turn ``a`` into ``b``."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def levenshtein_similarity(a: str, b: str) -> float:
    """Edit distance rescaled to a ``[0, 1]`` similarity by the longer length."""
    if not a and not b:
        return math.nan
    longest = max(len(a), len(b))
    if longest == 0:
        return math.nan
    return 1.0 - levenshtein_distance(a, b) / longest


def jaro(a: str, b: str) -> float:
    """Jaro similarity: matching characters within a sliding window, minus transpositions."""
    if a == b:
        return 1.0 if a else math.nan
    len_a, len_b = len(a), len(b)
    if len_a == 0 or len_b == 0:
        return 0.0
    window = max(len_a, len_b) // 2 - 1
    window = max(window, 0)
    a_matched = [False] * len_a
    b_matched = [False] * len_b
    matches = 0
    for i in range(len_a):
        start = max(0, i - window)
        end = min(i + window + 1, len_b)
        for j in range(start, end):
            if not b_matched[j] and a[i] == b[j]:
                a_matched[i] = b_matched[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    transpositions = 0
    k = 0
    for i in range(len_a):
        if a_matched[i]:
            while not b_matched[k]:
                k += 1
            if a[i] != b[k]:
                transpositions += 1
            k += 1
    transpositions //= 2
    return (matches / len_a + matches / len_b + (matches - transpositions) / matches) / 3.0


def jaro_winkler(a: str, b: str, prefix_weight: float = 0.1, max_prefix: int = 4) -> float:
    """Jaro similarity with a bonus for a shared prefix (favours typos late in a string)."""
    base = jaro(a, b)
    if math.isnan(base):
        return math.nan
    prefix = 0
    for ca, cb in zip(a, b, strict=False):
        if ca != cb:
            break
        prefix += 1
        if prefix == max_prefix:
            break
    return base + prefix * prefix_weight * (1.0 - base)


def jaccard(a: str, b: str) -> float:
    """Jaccard overlap of the whitespace token sets of ``a`` and ``b``."""
    if not a and not b:
        return math.nan
    set_a, set_b = set(a.split()), set(b.split())
    if not set_a and not set_b:
        return math.nan
    union = set_a | set_b
    if not union:
        return math.nan
    return len(set_a & set_b) / len(union)


def date_similarity(a: str, b: str, scale_days: float = 3650.0) -> float:
    """Closeness of two ISO dates: 1.0 when equal, decaying with the day gap (numeric closeness)."""
    if not a or not b:
        return math.nan
    try:
        days = abs((date.fromisoformat(a) - date.fromisoformat(b)).days)
    except ValueError:
        return math.nan
    return max(0.0, 1.0 - days / scale_days)
