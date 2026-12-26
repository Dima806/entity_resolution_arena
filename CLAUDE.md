# entity_resolution_arena

Entity Resolution / record linkage / deduplication ARENA built on a PLANTED-IDENTITY record set.
We generate a known population of real-world entities, corrupt each into several near-identical
records the way real signup forms do (typos, nicknames, reordered names, abbreviated addresses,
missing fields, formatting drift), and keep the hidden map of which record belongs to which entity.
Every method is then scored against that planted truth. 6 notebooks, 1 Streamlit app, a `src/` library.

Sibling of `semantic_duplication_101` (that resolves duplicate CODE; this resolves duplicate RECORDS).
Cross-links: `vector_search_101` (embeddings as one similarity signal), `feature_store_101` (a stable
resolved entity id is what a feature store keys on), `lead_scoring_arena` (a customer counted twice
breaks every per-customer number).

## Thesis (keep this in view for every change)

Exact-match dedupe ("GROUP BY email", normalized-name match) catches only byte-identical records,
which are the easy case and the rare one. The costly duplicates DIFFER (Bob vs Robert, a transposed
postcode digit, a maiden name, an abbreviated street) precisely because that difference is why data
entry missed them. So a large share of "unique customers" are ONE person counted several times:
histories split, counts inflated, every per-customer metric (LTV, churn, frequency) wrong.

The fix is the real pipeline, built from scratch and measured against the planted truth:

    NORMALIZE  ->  BLOCK  ->  SCORE pairs  ->  CLUSTER into entities

- Exact match: near-perfect precision, terrible recall.
- All-pairs fuzzy: accurate but QUADRATIC, so unrunnable at scale (it is the precision anchor, not the answer).
- Full pipeline: recovers the large majority of true duplicates at tractable cost on 2 CPU cores.

## Narrative arc (notebooks, in order)

1. `01_the_duplicate_problem.ipynb` - plant entities, corrupt into records, run exact-match dedupe,
   reveal against planted truth how many real duplicates it missed and how inflated the customer count is.
2. `02_blocking_the_quadratic_wall.ipynb` - all-pairs comparison count explodes with table size; introduce
   blocking (keys, sorted-neighbourhood) and measure BOTH comparison reduction AND candidate recall.
3. `03_scoring_the_pairs.ipynb` - build the similarity functions from scratch, combine into a match score
   (rules + Fellegi-Sunter, optional learned classifier), plot the precision-recall tradeoff of the threshold.
4. `04_clustering_into_entities.ipynb` - show pair-by-pair merging is order-dependent and inconsistent, then
   resolve with connected components so transitivity holds; compare recovered entity count to truth.
5. `05_the_arena.ipynb` - THE SHOWPIECE. Score exact / normalize-only / all-pairs / full pipeline on pair
   P/R/F1 and recovered-vs-true entity count, plus the comparison-count blowup. The whole story in one place.
6. `06_what_to_actually_do.ipynb` - the honest framework and when exact match is genuinely enough; ship the
   generator and pipeline so the reader can resolve their own records.

Keep each notebook under 4 minutes on 2 cores. `/compact` at notebook boundaries.

## Repository layout (where things live)

    config/settings.yaml      single source of tunable knobs: #entities, duplicates-per-entity,
                              corruption rates, blocking keys, seeds. Loaded via pydantic-settings.
    src/config.py             typed settings model (pydantic) that reads config/settings.yaml.
    src/generate/entities.py  the true underlying population (people / businesses: name, email, phone,
                              address, date fields).
    src/generate/corrupt.py   realistic record corruptions with a KNOWN match label; writes the record set
                              plus the ground-truth record->entity map. `make generate` runs this.
    src/resolve/normalize.py  cleaning / standardization (the honest first step; a precondition, not a fix).
    src/resolve/blocking.py   candidate generation (blocking keys, sorted-neighbourhood). NEVER all-pairs.
    src/resolve/similarity.py Jaro-Winkler, Levenshtein, token / Jaccard, numeric/date closeness. FROM SCRATCH.
    src/resolve/pair_score.py combine signals into a match score: rules + Fellegi-Sunter + optional classifier.
    src/resolve/cluster.py    connected components / transitive closure of matched pairs -> entities.
    src/evaluation/pairwise.py       pair precision / recall / F1 vs the planted truth.
    src/evaluation/cluster_metrics.py cluster quality and recovered-vs-true entity count.
    src/evaluation/comparison.py     the arena harness across methods. `make resolve` runs this.
    src/visualisation.py      shared matplotlib plotting helpers (validated palette, save_fig) for notebooks and app.
    app/streamlit_app.py      corruption lab, pair explorer, the arena, threshold dial.
    tools/check_conventions.py house + project convention checks (see Guardrails).
    tools/vulture_whitelist.py dead-code whitelist (hand-checked, never auto-generated blindly).
    tests/                    behaviour tests vs planted truth (see Testing).
    data/                     generated record set + ground truth (produced by `make generate`).
    outputs/figures/          18 PNG figures exported for the notebooks and the article.
    outputs/tables/           JSON + CSV results per notebook and the arena (the numeric artifacts).

## Stack and constraints

Python 3.11+. Package manager: `uv` ONLY (no pip, no conda, no poetry). CPU only, no GPU.
Target environment: a 2-CPU / 8 GB GitHub Codespace. Record tables are tens of thousands of rows;
candidate pairs are bounded by blocking; resolve runs in seconds to a couple of minutes.

Runtime deps: numpy, scipy, pandas, scikit-learn, rapidfuzz (fast string similarity cross-check),
recordlinkage (comparison + Fellegi-Sunter cross-check), matplotlib, plotly, streamlit, pydantic,
pydantic-settings, pyyaml. Optional extra `splink` (DuckDB probabilistic linkage, keyless) as a scalable cross-check.
Dev deps: pytest, ruff, ty, vulture, jupyter, ipykernel, nbconvert, nbclient.

## Configuration and reproducibility

- All tunable knobs live in `config/settings.yaml` and are read through the typed model in `src/config.py`.
  Do not scatter magic numbers through the code or notebooks; add a field to the settings model instead.
- Everything random is seeded from config. The same seed must reproduce the same population, the same
  corruption, and the same metrics. Blocking recall, pair F1, and the recovered-vs-true entity count are
  all ASSERTED against the planted truth, so non-determinism breaks the build.

## Domain concepts (the vocabulary the code uses)

- Entity vs record: an ENTITY is a real-world person/business; a RECORD is one row that refers to an entity.
  An entity appears as several records. The planted truth is the hidden record->entity map.
- Normalization: lowercase, trim, standardize phone/postcode, parse names. A precondition for blocking and
  scoring, not a solution on its own.
- Blocking: partition records into candidate buckets (by a blocking key, by sorted-neighbourhood windows) so
  only plausible pairs are scored. Measure TWO things: comparison reduction and CANDIDATE RECALL (the fraction
  of true pairs kept). A block that drops a true pair caps the whole pipeline: BLOCKING SETS THE CEILING.
  Multi-pass blocking (union of several keys) is the mitigation for dropped pairs.
- Similarity: Jaro-Winkler and Levenshtein (edit distance) for strings, token / Jaccard for multi-word fields,
  numeric and date closeness. Implemented from scratch in `similarity.py`; rapidfuzz is a speed/accuracy cross-check.
- Pair scoring: a match is a WEIGHING of several weak signals, not one string compare. Rule-based scorer,
  Fellegi-Sunter probabilistic weights (m/u probabilities -> agreement weights -> match thresholds), and an
  optional learned classifier trained on the planted labels.
- Threshold: the precision/recall tradeoff. Choose it from the cost your use case carries. A merge is costly
  and hard to undo, so lean to PRECISION when unsure.
- Clustering: connected components / transitive closure over matched pairs. If A~B and B~C then all three are
  one entity, even if A~C scored low. Pair-by-pair merging is order-dependent and inconsistent: do not do it.
  The output of resolution is CLUSTERS, not pairs.
- Stable resolved entity id: emit a stable id per resolved cluster so downstream joins key on the real entity
  (the handoff to feature_store_101).

## Coding conventions

- FROM SCRATCH is the point. Blocking, similarity, pair scoring, and clustering are built and measured in
  `src/resolve/`. recordlinkage and splink are positioned as CROSS-CHECKS, never as the primary implementation.
  Reach for a library only to validate a from-scratch result, and say so at the call site.
- Line length 99. Format with `ruff format`; lint with `ruff check` (rules E, F, W, I, UP, N, B, A, SIM, PTH).
  Type-check `src/` with `ty`. Prefer `pathlib` over `os.path` (PTH is on).
- Pure functions where practical; pass the settings model in rather than reading globals. Keep I/O at the edges
  (generate writes data/, evaluation writes outputs/figures/).
- No em dashes anywhere in the repo (code, comments, notebooks, docs). Use a hyphen, colon, or parentheses.
  `make conventions` fails the build on an em dash.
- uv-only: every command runs through `uv run ...`. Never invoke pip/conda/poetry.

## Guardrails (mechanical, not prose)

- `make lint` = ruff format + ruff check --fix + ty check.
- `make deadcode` = vulture INVENTORY (review it; the whitelist is hand-checked, nothing is auto-deleted).
- `make conventions` = `tools/check_conventions.py`: no em dashes, uv-only, notebooks named 01-06, and the
  PROJECT rule BLOCKING-BEFORE-PAIRWISE.
- BLOCKING-BEFORE-PAIRWISE: the pipeline MUST block before it scores. An all-pairs O(n^2) comparison over the
  full record set is rejected. The only place all-pairs is allowed is the explicit "all-pairs fuzzy" arena
  baseline, which exists to show that it does not scale.
- `make guardrails` = deadcode + conventions. `make ci` = lint + guardrails + test. Run `make ci` before
  calling a change done.

## Testing and acceptance

- Tests verify REQUIRED BEHAVIOUR against the planted truth, not that a function was called a certain way:
  - every record maps to a true entity and corruptions are labelled (`test_generate.py`),
  - blocking cuts comparisons while keeping true pairs / candidate recall (`test_blocking.py`),
  - from-scratch similarities match a reference implementation (`test_similarity.py`),
  - the full block-score-cluster pipeline beats exact match on pair F1 (`test_pipeline.py`),
  - transitive closure yields consistent entities and the recovered count approaches the truth (`test_clustering.py`).
- WITHHOLD rule: if a pair's match cannot be established with enough confidence, leave the records UNMERGED.
  A wrong merge is costly and hard to undo; an unverifiable merge is not acceptable. The arena reports both
  error directions, not a single F1.

## Commands

    make setup       first-time setup (installs uv if missing, uv sync --all-extras, registers the kernel)
    make generate    generate the planted-entity record set + ground truth to data/
    make resolve     run the full pipeline and the arena
    make lint        ruff format + ruff check + ty
    make guardrails  deadcode + conventions
    make test        pytest (add make test-cov for coverage)
    make notebooks   execute all notebooks (4-minute timeout each)
    make run         Streamlit app   |   make lab   JupyterLab
    make ci          lint + guardrails + test (run before declaring a change done)
    make dev         fast loop: lint + test

## Definition of done (success thresholds)

- Every record maps to a true entity; corruptions are labelled (asserted).
- Exact match misses most true duplicate pairs and inflates the entity count (demonstrated).
- Blocking cuts comparisons sharply while keeping most true pairs (candidate recall asserted).
- From-scratch similarities match a reference (asserted).
- The full pipeline beats exact match on pair F1 (asserted).
- Clustering yields consistent entities; recovered count approaches the truth (asserted).
- All open-source, CPU, no GPU, keyless; every notebook runs under 4 min on 2 cores.
- `make lint`, `make conventions` (zero findings), and `make test` all pass.

## Data and ethics policy

Primarily synthetic with planted identity, because honest scoring needs to know which records are truly the
same entity (real data never hands you that). Corruptions are drawn from documented real patterns with tunable
rates. An optional notebook may use a public, keyless, gold-standard linkage benchmark (for example the classic
restaurant or bibliographic record-linkage datasets distributed for research) to show the effects hold on real
corruptions. Nothing is scraped; no API key, login, or registration is ever used. Resolving people is sensitive:
use only synthetic or public research data, treat resolved ids as internal joins, and never target a real individual.

## Token rules

- Caveman mode: ON. Code-first, minimal prose, no filler.
- `/compact` at notebook boundaries.
