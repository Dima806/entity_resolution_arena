"""Corrupt the true population into a record set with a KNOWN match label.

Each entity is written into the records a few times. The first copy is clean; the rest get the
ordinary corruptions a signup form produces, drawn independently at the rates in ``config``. Every
record keeps ``entity_id`` (the hidden truth) and a ``corruptions`` tag listing what was applied,
so the arena can score any method against the planted truth.

Run as ``python -m src.generate.corrupt`` (``make generate``) to write the data to ``data/``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import Settings, get_settings
from src.generate.entities import ALT_LAST_NAMES, EMAIL_DOMAINS, NICKNAMES, generate_entities

STREET_ABBREVIATIONS: dict[str, str] = {
    "Street": "St",
    "Avenue": "Ave",
    "Road": "Rd",
    "Lane": "Ln",
    "Drive": "Dr",
    "Boulevard": "Blvd",
    "Court": "Ct",
    "Place": "Pl",
}

# Fields that may be blanked by the missing-field corruption (name and email are never both lost).
DROPPABLE_FIELDS: list[str] = ["phone", "street", "city", "postcode", "dob"]
TYPO_FIELDS: list[str] = ["first_name", "last_name", "street", "city", "postcode"]


def _char_typo(rng: np.random.Generator, text: str) -> str:
    """Apply one realistic single-character edit (substitute, transpose, delete, or insert)."""
    if len(text) < 2:
        return text
    pos = int(rng.integers(0, len(text)))
    op = rng.choice(["substitute", "transpose", "delete", "insert"])
    chars = list(text)
    if op == "substitute":
        chars[pos] = chr(int(rng.integers(97, 123)))
    elif op == "transpose" and pos < len(chars) - 1:
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
    elif op == "delete":
        del chars[pos]
    else:
        chars.insert(pos, chr(int(rng.integers(97, 123))))
    return "".join(chars)


def _abbreviate_street(street: str) -> str:
    """Replace a street type with its abbreviation (Street -> St)."""
    parts = street.split()
    if parts and parts[-1] in STREET_ABBREVIATIONS:
        parts[-1] = STREET_ABBREVIATIONS[parts[-1]]
    return " ".join(parts)


def _reformat_phone(rng: np.random.Generator, phone: str) -> str:
    """Re-present the same digits in a different format (normalisation should unify these)."""
    digits = "".join(ch for ch in phone if ch.isdigit())
    styles = [
        f"{digits[:3]}-{digits[3:6]}-{digits[6:]}",
        f"{digits[:3]}.{digits[3:6]}.{digits[6:]}",
        f"+1 {digits[:3]} {digits[3:6]} {digits[6:]}",
        digits,
    ]
    return str(rng.choice(styles))


def _alt_email(rng: np.random.Generator, first: str, last: str) -> str:
    """A genuinely different email for the same person (work vs personal, initials, digits)."""
    domain = str(rng.choice(EMAIL_DOMAINS))
    local_styles = [
        f"{first[0]}{last}".lower(),
        f"{first}_{last}".lower(),
        f"{first}{last}{int(rng.integers(1, 99))}".lower(),
        f"{last}.{first}".lower(),
    ]
    return f"{rng.choice(local_styles)}@{domain}"


def _corrupt_record(
    base: dict[str, object], rng: np.random.Generator, settings: Settings
) -> tuple[dict[str, object], list[str]]:
    """Return a corrupted copy of one record plus the list of corruption tags applied."""
    cfg = settings.corruption
    rec = dict(base)
    tags: list[str] = []
    first = str(rec["first_name"])
    last = str(rec["last_name"])

    if rng.random() < cfg.nickname_rate and first in NICKNAMES:
        rec["first_name"] = NICKNAMES[first]
        tags.append("nickname")
    elif rng.random() < cfg.abbreviation_rate:
        rec["first_name"] = f"{first[0]}."
        tags.append("abbrev_first")

    if rng.random() < cfg.maiden_name_rate:
        rec["last_name"] = str(rng.choice(ALT_LAST_NAMES))
        tags.append("maiden_name")

    if rng.random() < cfg.reorder_rate:
        rec["first_name"], rec["last_name"] = rec["last_name"], rec["first_name"]
        tags.append("reorder_name")

    if rng.random() < cfg.alt_email_rate:
        rec["email"] = _alt_email(rng, first, last)
        tags.append("alt_email")
    elif rng.random() < cfg.typo_rate:
        local, _, domain = str(rec["email"]).partition("@")
        rec["email"] = f"{_char_typo(rng, local)}@{domain}"
        tags.append("email_typo")

    for field in TYPO_FIELDS:
        if rng.random() < cfg.typo_rate:
            rec[field] = _char_typo(rng, str(rec[field]))
            tags.append(f"typo_{field}")

    if rng.random() < cfg.abbreviation_rate:
        rec["street"] = _abbreviate_street(str(rec["street"]))
        tags.append("abbrev_street")

    if rng.random() < cfg.formatting_rate:
        rec["phone"] = _reformat_phone(rng, str(rec["phone"]))
        tags.append("format_phone")
    if rng.random() < cfg.formatting_rate:
        pc = str(rec["postcode"])
        rec["postcode"] = f"{pc[:2]} {pc[2:]}"
        tags.append("format_postcode")
    if rng.random() < cfg.formatting_rate:
        rec["email"] = str(rec["email"]).upper()
        tags.append("format_email_case")

    if rng.random() < cfg.missing_field_rate:
        field = str(rng.choice(DROPPABLE_FIELDS))
        rec[field] = ""
        tags.append(f"missing_{field}")

    return rec, tags


def corrupt_entities(entities: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Expand each entity into 1..max_duplicates records with labelled corruptions."""
    rng = np.random.default_rng(settings.seed + 1)
    pop = settings.population
    records: list[dict[str, object]] = []
    record_id = 0
    for row in entities.to_dict("records"):
        if rng.random() < pop.duplicate_rate:
            n_records = int(rng.integers(2, pop.max_duplicates + 1))
        else:
            n_records = 1
        for copy_index in range(n_records):
            if copy_index == 0:
                rec, tags = dict(row), []
            else:
                rec, tags = _corrupt_record(row, rng, settings)
            rec["record_id"] = record_id
            rec["corruptions"] = ",".join(tags)
            rec["is_corrupted"] = bool(tags)
            records.append(rec)
            record_id += 1
    columns = [
        "record_id",
        "entity_id",
        "first_name",
        "last_name",
        "email",
        "phone",
        "street",
        "city",
        "postcode",
        "dob",
        "corruptions",
        "is_corrupted",
    ]
    return pd.DataFrame(records, columns=pd.Index(columns))


def generate_dataset(settings: Settings | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and return ``(entities, records)``: the truth population and its corrupted records."""
    settings = settings or get_settings()
    entities = generate_entities(settings)
    records = corrupt_entities(entities, settings)
    return entities, records


def save_dataset(
    entities: pd.DataFrame, records: pd.DataFrame, settings: Settings
) -> dict[str, int]:
    """Write entities and records to ``data/`` as CSV and return a small summary."""
    data_dir = settings.resolved_paths().data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    entities.to_csv(data_dir / "entities.csv", index=False)
    records.to_csv(data_dir / "records.csv", index=False)
    summary = {
        "n_entities": int(len(entities)),
        "n_records": int(len(records)),
        "n_duplicate_records": int(records["is_corrupted"].sum()),
        "n_singletons": int((records.groupby("entity_id").size() == 1).sum()),
    }
    (data_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_records(settings: Settings | None = None) -> pd.DataFrame:
    """Load the previously generated records, preserving leading zeros and blank fields."""
    settings = settings or get_settings()
    path = settings.resolved_paths().data_dir / "records.csv"
    string_fields = [
        "first_name",
        "last_name",
        "email",
        "phone",
        "street",
        "city",
        "postcode",
        "dob",
        "corruptions",
    ]
    return pd.read_csv(path, dtype=dict.fromkeys(string_fields, str), keep_default_na=False)


def main() -> None:
    """Generate the dataset, write it to ``data/``, and print a one-line summary."""
    settings = get_settings()
    entities, records = generate_dataset(settings)
    summary = save_dataset(entities, records, settings)
    inflation = summary["n_records"] / summary["n_entities"]
    print(
        f"Wrote {summary['n_records']} records for {summary['n_entities']} entities "
        f"({inflation:.2f}x inflation) to {settings.paths.data_dir}/"
    )


if __name__ == "__main__":
    main()
