"""Standardization: the honest first step, and a precondition for blocking and scoring.

Normalization recovers only formatting-level differences (case, punctuation, phone and postcode
layout, abbreviated street types, swapped name order). It cannot recover a typo, a nickname, or a
different email: that is the whole point of the arena, and the reason normalization is a precondition
rather than a solution. Every ``n_*`` column added here feeds blocking and the pairwise scorer.
"""

from __future__ import annotations

import re

import pandas as pd

# Street-type variants all collapse to one canonical token, so "Street"/"St." compare as equal.
STREET_TYPE_CANON: dict[str, str] = {
    "street": "st",
    "st": "st",
    "avenue": "ave",
    "ave": "ave",
    "road": "rd",
    "rd": "rd",
    "lane": "ln",
    "ln": "ln",
    "drive": "dr",
    "dr": "dr",
    "boulevard": "blvd",
    "blvd": "blvd",
    "court": "ct",
    "ct": "ct",
    "place": "pl",
    "pl": "pl",
}

_PUNCT = re.compile(r"[^a-z0-9\s]")
_SPACES = re.compile(r"\s+")


def _clean(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    text = _PUNCT.sub(" ", text.lower())
    return _SPACES.sub(" ", text).strip()


def normalize_name(text: str) -> str:
    """Normalize a single name token field."""
    return _clean(text)


def normalize_email(text: str) -> str:
    """Lowercase and trim an email; formatting-only drift (case, dots) is unified here."""
    return text.strip().lower()


def normalize_phone(text: str) -> str:
    """Reduce a phone number to its digits, dropping a leading country-code 1."""
    digits = re.sub(r"\D", "", text)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits


def normalize_postcode(text: str) -> str:
    """Reduce a postcode to digits (drops the spacing added by formatting drift)."""
    return re.sub(r"\D", "", text)


def normalize_street(text: str) -> str:
    """Clean a street address and canonicalize its street-type token."""
    cleaned = _clean(text)
    if not cleaned:
        return ""
    tokens = [STREET_TYPE_CANON.get(tok, tok) for tok in cleaned.split()]
    return " ".join(tokens)


def normalize_records(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with standardized ``n_*`` columns the resolver reads.

    ``n_full_name`` holds the sorted name tokens, so a swapped first/last name normalizes to the
    same value (it makes the name comparison order-invariant).
    """
    out = df.copy()
    out["n_first_name"] = df["first_name"].map(normalize_name)
    out["n_last_name"] = df["last_name"].map(normalize_name)
    out["n_email"] = df["email"].map(normalize_email)
    out["n_email_local"] = out["n_email"].map(lambda e: e.partition("@")[0])
    out["n_phone"] = df["phone"].map(normalize_phone)
    out["n_street"] = df["street"].map(normalize_street)
    out["n_city"] = df["city"].map(normalize_name)
    out["n_postcode"] = df["postcode"].map(normalize_postcode)
    out["n_dob"] = df["dob"].map(lambda d: d.strip())
    out["n_full_name"] = [
        " ".join(sorted(f"{f} {g}".split()))
        for f, g in zip(out["n_first_name"], out["n_last_name"], strict=True)
    ]
    return out
