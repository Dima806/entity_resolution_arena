"""House and project convention checks (``make conventions``).

Mechanical, not prose. Exits non-zero on any finding so CI fails fast. Rules:

1. no em dashes anywhere (literal or the ``\\u2014`` escape notebooks encode it as);
2. uv-only: no ``pip install`` / ``conda`` / ``poetry`` invocations;
3. notebooks are named ``01_..`` through ``06_..``;
4. blocking-before-pairwise: the scorer consumes candidate pairs, and nothing in ``src/resolve``
   except ``blocking.py`` enumerates pairs itself (``combinations`` / ``itertools.product``).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).resolve()

SKIP_DIRS = {
    ".git",
    ".venv",
    "data",
    "outputs",
    ".llm",
    ".ipynb_checkpoints",
    "__pycache__",
    ".ruff_cache",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
}
SCAN_SUFFIXES = {".py", ".md", ".toml", ".yaml", ".yml", ".ipynb", ".cfg", ".txt"}

EM_DASH = "\u2014"
EM_DASH_ESCAPE = "\\u2014"
NOTEBOOK_PATTERN = re.compile(r"^0[1-6]_.+\.ipynb$")
FORBIDDEN_COMMANDS = (
    "pip install",
    "conda install",
    "conda create",
    "poetry add",
    "poetry install",
)
PAIR_ENUMERATION = ("combinations(", "itertools.product(", ".product(")

Finding = tuple[str, str, int, str]


def _iter_files() -> list[Path]:
    paths: list[Path] = []
    for path in PROJECT_ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
            continue
        if path.resolve() == SELF:
            continue
        if path.name == "Makefile" or path.suffix in SCAN_SUFFIXES:
            paths.append(path)
    return paths


def _rel(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def check_em_dashes(paths: list[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths:
        for lineno, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
            if EM_DASH in line or EM_DASH_ESCAPE in line:
                findings.append(
                    ("em-dash", _rel(path), lineno, "use a hyphen, colon, or parentheses")
                )
    return findings


def check_uv_only(paths: list[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths:
        for lineno, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
            if "uv pip" in line:
                continue
            for command in FORBIDDEN_COMMANDS:
                if command in line:
                    findings.append(
                        ("uv-only", _rel(path), lineno, f"'{command}' is not allowed; use uv")
                    )
    return findings


def check_notebook_names() -> list[Finding]:
    notebooks_dir = PROJECT_ROOT / "notebooks"
    if not notebooks_dir.is_dir():
        return []
    findings: list[Finding] = []
    for path in sorted(notebooks_dir.glob("*.ipynb")):
        if not NOTEBOOK_PATTERN.match(path.name):
            findings.append(("notebook-name", _rel(path), 0, "name notebooks 01_.. through 06_.."))
    return findings


def check_blocking_before_pairwise() -> list[Finding]:
    findings: list[Finding] = []
    resolve_dir = PROJECT_ROOT / "src" / "resolve"

    scorer = resolve_dir / "pair_score.py"
    text = scorer.read_text(errors="replace")
    if "def score_candidate_pairs(" not in text or "candidate_pairs" not in text:
        findings.append(
            (
                "blocking-before-pairwise",
                _rel(scorer),
                0,
                "pair_score must expose score_candidate_pairs(df, candidate_pairs, ...)",
            )
        )

    for path in sorted(resolve_dir.glob("*.py")):
        if path.name == "blocking.py":  # blocking is the one place within-bucket pairs are made
            continue
        for lineno, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
            if any(token in line for token in PAIR_ENUMERATION):
                findings.append(
                    (
                        "blocking-before-pairwise",
                        _rel(path),
                        lineno,
                        "resolve must consume candidate pairs from blocking, not enumerate all pairs",
                    )
                )
    return findings


def main() -> int:
    paths = _iter_files()
    findings: list[Finding] = []
    findings += check_em_dashes(paths)
    findings += check_uv_only(paths)
    findings += check_notebook_names()
    findings += check_blocking_before_pairwise()

    if not findings:
        print(f"conventions: 0 findings across {len(paths)} files.")
        return 0

    for rule, path, lineno, message in sorted(findings):
        location = f"{path}:{lineno}" if lineno else path
        print(f"  [{rule}] {location}: {message}")
    print(f"\nconventions: {len(findings)} finding(s).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
