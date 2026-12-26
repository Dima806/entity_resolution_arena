"""Pairwise scoring: weigh several weak signals into a single match score.

A match is never one string compare. Here the from-scratch similarities become a feature vector per
candidate pair, and that vector is turned into a score three ways: a transparent rule-based weighted
mean, the classic Fellegi-Sunter probabilistic weights (fit unsupervised with EM, from scratch), and
an optional learned classifier on the planted labels. Missing fields are ``nan`` and are skipped,
not counted as disagreement.

Scoring only ever consumes ``candidate_pairs`` from blocking; it never enumerates pairs itself.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import Settings
from src.resolve.similarity import date_similarity, jaccard, jaro_winkler, levenshtein_similarity

Pair = tuple[int, int]


def _jw(a: str, b: str) -> float:
    return jaro_winkler(a, b) if a and b else float("nan")


def _edit(a: str, b: str) -> float:
    if not a or not b:
        return float("nan")
    return 1.0 if a == b else levenshtein_similarity(a, b)


def _street(a: str, b: str) -> float:
    if not a or not b:
        return float("nan")
    return 0.5 * jaccard(a, b) + 0.5 * jaro_winkler(a, b)


# (feature name, similarity function, normalized column it reads).
FEATURE_SPECS: list[tuple[str, Callable[[str, str], float], str]] = [
    ("first_name", _jw, "n_first_name"),
    ("last_name", _jw, "n_last_name"),
    ("email", _jw, "n_email"),
    ("phone", _edit, "n_phone"),
    ("street", _street, "n_street"),
    ("city", _jw, "n_city"),
    ("postcode", _edit, "n_postcode"),
    ("dob", date_similarity, "n_dob"),
]

# Similarity at or above which a field "agrees", for the Fellegi-Sunter binary comparison vector.
AGREE_THRESHOLDS: dict[str, float] = {
    "first_name": 0.88,
    "last_name": 0.88,
    "email": 0.92,
    "phone": 0.95,
    "street": 0.72,
    "city": 0.90,
    "postcode": 0.95,
    "dob": 0.95,
}


def pair_features(df: pd.DataFrame, candidate_pairs: Iterable[Pair]) -> pd.DataFrame:
    """Build the per-pair feature matrix (one similarity column per field, ``nan`` when missing)."""
    pairs = sorted(candidate_pairs)
    index = (
        pd.MultiIndex.from_tuples(pairs, names=["i", "j"])
        if pairs
        else pd.MultiIndex.from_tuples([], names=["i", "j"])
    )
    columns: dict[str, list[float]] = {}
    for name, func, col in FEATURE_SPECS:
        values = df[col].to_numpy()
        columns[name] = [func(values[i], values[j]) for i, j in pairs]
    return pd.DataFrame(columns, index=index, dtype=float)


def rule_score(features: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Weighted mean of the present (non-missing) similarities, in ``[0, 1]``."""
    if features.empty:
        return pd.Series(dtype=float, index=features.index)
    weight_vec = np.array([weights.get(name, 1.0) for name in features.columns])
    values = features.to_numpy(dtype=float)
    present = ~np.isnan(values)
    numerator = np.nansum(values * weight_vec, axis=1)
    denominator = (present * weight_vec).sum(axis=1)
    scores = np.divide(numerator, denominator, out=np.zeros(len(values)), where=denominator > 0)
    return pd.Series(scores, index=features.index, name="score")


def fellegi_sunter_scores(features: pd.DataFrame, iterations: int = 30) -> pd.Series:
    """Unsupervised Fellegi-Sunter posterior match probability, fit by EM from scratch.

    The latent match indicator is estimated with expectation-maximization over the binary agreement
    patterns, giving each field its m-weight (agreement given a match) and u-weight (agreement by
    chance). The returned score is the posterior P(match | pattern).
    """
    if features.empty:
        return pd.Series(dtype=float, index=features.index)
    names = list(features.columns)
    values = features.to_numpy(dtype=float)
    thresholds = np.array([AGREE_THRESHOLDS[name] for name in names])
    present = ~np.isnan(values)
    agree = np.where(present, values >= thresholds, False)

    eps = 1e-4
    m = np.full(len(names), 0.9)
    u = np.full(len(names), 0.1)
    p = 0.2
    gamma = np.full(len(values), p)
    for _ in range(iterations):
        log_m = np.where(present, np.where(agree, np.log(m), np.log1p(-m)), 0.0)
        log_u = np.where(present, np.where(agree, np.log(u), np.log1p(-u)), 0.0)
        logit = np.clip((np.log1p(-p) + log_u.sum(1)) - (np.log(p) + log_m.sum(1)), -700, 700)
        gamma = 1.0 / (1.0 + np.exp(logit))
        p = float(np.clip(gamma.mean(), eps, 1 - eps))
        match_mass = gamma.sum()
        nonmatch_mass = (1.0 - gamma).sum()
        for f in range(len(names)):
            pres = present[:, f]
            ag = agree[:, f] & pres
            denom_m = (gamma * pres).sum()
            denom_u = ((1.0 - gamma) * pres).sum()
            if denom_m > 0:
                m[f] = np.clip(gamma[ag].sum() / denom_m, eps, 1 - eps)
            if denom_u > 0:
                u[f] = np.clip((1.0 - gamma)[ag].sum() / denom_u, eps, 1 - eps)
        if match_mass == 0 or nonmatch_mass == 0:
            break
    return pd.Series(gamma, index=features.index, name="score")


def label_pairs(index: pd.Index, true_pairs: set[Pair]) -> np.ndarray:
    """Boolean vector marking which feature rows are true duplicate pairs."""
    return np.array([(int(i), int(j)) in true_pairs for i, j in index], dtype=bool)


def train_classifier(features: pd.DataFrame, labels: np.ndarray) -> LogisticRegression:
    """Fit a logistic-regression matcher on the planted labels (the optional learned scorer)."""
    design = np.nan_to_num(features.to_numpy(dtype=float), nan=0.0)
    model = LogisticRegression(max_iter=1000)
    model.fit(design, labels)
    return model


def classifier_scores(features: pd.DataFrame, model: LogisticRegression) -> pd.Series:
    """Score candidate pairs with a trained classifier (probability of match)."""
    if features.empty:
        return pd.Series(dtype=float, index=features.index)
    design = np.nan_to_num(features.to_numpy(dtype=float), nan=0.0)
    return pd.Series(model.predict_proba(design)[:, 1], index=features.index, name="score")


def score_candidate_pairs(
    df: pd.DataFrame,
    candidate_pairs: Iterable[Pair],
    settings: Settings,
    method: str = "rules",
    classifier: LogisticRegression | None = None,
) -> pd.Series:
    """Score candidate pairs from blocking with the chosen method (rules / fellegi_sunter / classifier).

    This is the only scoring entrypoint the pipeline calls, and it consumes ``candidate_pairs``; it
    never enumerates pairs itself. That is the mechanical half of blocking-before-pairwise.
    """
    features = pair_features(df, candidate_pairs)
    if method == "rules":
        return rule_score(features, settings.pair_score.field_weights)
    if method == "fellegi_sunter":
        return fellegi_sunter_scores(features)
    if method == "classifier":
        if classifier is None:
            raise ValueError("the 'classifier' method needs a model from train_classifier")
        return classifier_scores(features, classifier)
    raise ValueError(f"unknown scoring method: {method!r}")


def matched_pairs(scores: pd.Series, threshold: float) -> set[Pair]:
    """The set of pairs scored at or above ``threshold`` (the merges)."""
    kept = scores.index[scores.to_numpy() >= threshold]
    return {(int(i), int(j)) for i, j in kept}


def classify_withhold(
    scores: pd.Series, match_threshold: float, possible_threshold: float
) -> pd.Series:
    """Label each pair match / possible / non_match. The WITHHOLD rule leaves 'possible' unmerged."""
    labels = np.where(
        scores.to_numpy() >= match_threshold,
        "match",
        np.where(scores.to_numpy() >= possible_threshold, "possible", "non_match"),
    )
    return pd.Series(labels, index=scores.index, name="decision")
