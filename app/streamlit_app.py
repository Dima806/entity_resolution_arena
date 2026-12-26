"""Entity Resolution Arena: an interactive tour of the pipeline (``make run``).

Four panels: a corruption lab (tune the knobs, see labelled record groups), a pair explorer (every
similarity signal and the verdict for two records), the arena (methods vs the planted truth), and a
threshold dial (watch precision, recall, and the merged entity count move).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import get_settings
from src.evaluation.comparison import run_arena
from src.evaluation.pairwise import pair_metrics, threshold_sweep, true_pairs
from src.generate.corrupt import generate_dataset
from src.resolve.blocking import generate_candidate_pairs, soundex
from src.resolve.cluster import connected_components
from src.resolve.normalize import normalize_records
from src.resolve.pair_score import (
    FEATURE_SPECS,
    classify_withhold,
    matched_pairs,
    pair_features,
    rule_score,
)

st.set_page_config(page_title="Entity Resolution Arena", layout="wide")


@st.cache_data(show_spinner=False)
def _build(n_entities: int, duplicate_rate: float, corruption_scale: float) -> pd.DataFrame:
    """Generate records for the chosen knobs (cached per knob combination)."""
    settings = get_settings().model_copy(deep=True)
    settings.population.n_entities = n_entities
    settings.population.duplicate_rate = duplicate_rate
    base = get_settings().corruption
    for field in base.model_fields:
        setattr(settings.corruption, field, min(1.0, getattr(base, field) * corruption_scale))
    _, records = generate_dataset(settings)
    return records


@st.cache_data(show_spinner=False)
def _score(records: pd.DataFrame) -> pd.DataFrame:
    """Normalize, block, and rule-score the candidate pairs for the current records."""
    settings = get_settings()
    norm = normalize_records(records)
    candidates = generate_candidate_pairs(norm, settings.blocking.strategies)
    features = pair_features(norm, candidates)
    scores = rule_score(features, settings.pair_score.field_weights)
    truth = true_pairs(records)
    labels = [(int(i), int(j)) in truth for i, j in scores.index]
    return pd.DataFrame(
        {
            "i": [i for i, _ in scores.index],
            "j": [j for _, j in scores.index],
            "score": scores.to_numpy(),
            "true_pair": labels,
        }
    )


def corruption_lab(records: pd.DataFrame) -> None:
    """Show the inflation and a few labelled record groups."""
    st.subheader("Corruption lab")
    n_entities = records["entity_id"].nunique()
    col1, col2, col3 = st.columns(3)
    col1.metric("True entities", f"{n_entities:,}")
    col2.metric("Records", f"{len(records):,}")
    col3.metric("Inflation", f"{len(records) / n_entities:.2f}x")
    st.caption(
        "The database shows the records count as 'customers'. The truth is the entity count."
    )
    sizes = records.groupby("entity_id").size().sort_values(ascending=False)
    options = sizes[sizes > 1].index[:40].tolist()
    chosen = st.selectbox("Inspect an entity written several times", options)
    group = records[records["entity_id"] == chosen]
    st.dataframe(
        group[
            [
                "record_id",
                "first_name",
                "last_name",
                "email",
                "phone",
                "postcode",
                "dob",
                "corruptions",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )


def pair_explorer(records: pd.DataFrame) -> None:
    """Show every similarity signal and the verdict for two chosen records."""
    st.subheader("Pair explorer")
    settings = get_settings()
    norm = normalize_records(records)
    ids = records["record_id"].tolist()
    col_a, col_b = st.columns(2)
    rid_a = col_a.selectbox("Record A", ids, index=0)
    rid_b = col_b.selectbox("Record B", ids, index=min(1, len(ids) - 1))
    pos_a = int(records.index[records["record_id"] == rid_a][0])
    pos_b = int(records.index[records["record_id"] == rid_b][0])

    rows = []
    for name, func, col in FEATURE_SPECS:
        value = func(norm[col].to_numpy()[pos_a], norm[col].to_numpy()[pos_b])
        rows.append(
            {
                "field": name,
                "A": records[col.replace("n_", "", 1)].to_numpy()[pos_a]
                if col.replace("n_", "", 1) in records
                else "",
                "B": records[col.replace("n_", "", 1)].to_numpy()[pos_b]
                if col.replace("n_", "", 1) in records
                else "",
                "similarity": None if value != value else round(float(value), 3),
            }
        )
    features = pair_features(norm, [(min(pos_a, pos_b), max(pos_a, pos_b))])
    score = (
        float(rule_score(features, settings.pair_score.field_weights).iloc[0])
        if pos_a != pos_b
        else 1.0
    )
    verdict = classify_withhold(
        pd.Series([score]),
        settings.pair_score.match_threshold,
        settings.pair_score.possible_threshold,
    ).iloc[0]
    truly_same = records["entity_id"].to_numpy()[pos_a] == records["entity_id"].to_numpy()[pos_b]

    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    col1, col2, col3 = st.columns(3)
    col1.metric("Match score", f"{score:.3f}")
    col2.metric("Verdict", verdict)
    col3.metric("Truly same entity", "yes" if truly_same else "no")
    st.caption(
        f"Surname Soundex blocks: A={soundex(norm['n_last_name'].to_numpy()[pos_a])}, "
        f"B={soundex(norm['n_last_name'].to_numpy()[pos_b])}"
    )


def arena_panel(records: pd.DataFrame) -> None:
    """Score every method against the planted truth."""
    st.subheader("The arena")
    results, artifacts = run_arena(records, get_settings())
    st.caption(
        f"{artifacts['n_records']} records, {artifacts['true_entities']} true entities, "
        f"{artifacts['true_pairs']} true pairs."
    )
    st.dataframe(results.round(3), use_container_width=True)
    st.bar_chart(results[["precision", "recall", "f1"]])
    st.bar_chart(results[["pairs_compared"]])


def threshold_dial(scored: pd.DataFrame, records: pd.DataFrame) -> None:
    """Slide the match threshold and watch the metrics and merged entity count move."""
    st.subheader("Threshold dial")
    settings = get_settings()
    truth = true_pairs(records)
    threshold = st.slider("Match threshold", 0.0, 1.0, settings.pair_score.match_threshold, 0.01)
    scores = pd.Series(
        scored["score"].to_numpy(), index=pd.MultiIndex.from_arrays([scored["i"], scored["j"]])
    )
    merged = matched_pairs(scores, threshold)
    labels = connected_components(len(records), merged)
    predicted = {(int(i), int(j)) for i, j in merged}
    metrics = pair_metrics(predicted, truth)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precision", f"{metrics['precision']:.3f}")
    col2.metric("Recall", f"{metrics['recall']:.3f}")
    col3.metric("F1", f"{metrics['f1']:.3f}")
    col4.metric("Merged entities", f"{len(set(labels.tolist())):,}")
    decisions = classify_withhold(scores, threshold, settings.pair_score.possible_threshold)
    st.caption(f"Withheld (possible, left unmerged): {(decisions == 'possible').sum():,} pairs.")
    sweep = threshold_sweep(scores, truth).set_index("threshold")
    st.line_chart(sweep[["precision", "recall", "f1"]])


def main() -> None:
    st.title("Entity Resolution Arena")
    st.sidebar.header("Data knobs")
    n_entities = st.sidebar.slider("Entities", 200, 2000, 800, 100)
    duplicate_rate = st.sidebar.slider("Duplicate rate", 0.0, 1.0, 0.62, 0.02)
    corruption_scale = st.sidebar.slider("Corruption intensity", 0.0, 2.0, 1.0, 0.1)
    records = _build(n_entities, duplicate_rate, corruption_scale).reset_index(drop=True)
    scored = _score(records)

    lab, explorer, arena, dial = st.tabs(
        ["Corruption lab", "Pair explorer", "Arena", "Threshold dial"]
    )
    with lab:
        corruption_lab(records)
    with explorer:
        pair_explorer(records)
    with arena:
        arena_panel(records)
    with dial:
        threshold_dial(scored, records)


main()
