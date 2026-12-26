# entity_resolution_arena

**"GROUP BY email" says you have 2,270 customers. You actually have 1,200.**
The other 1,070 are duplicates that exact match cannot see, because the reason data
entry missed them is the very reason a byte-for-byte compare misses them too.

This repo is an **arena for entity resolution** (record linkage / deduplication). It
plants a known population of real-world entities, corrupts each into several
near-identical records the way real signup forms do (typos, nicknames, reordered
names, abbreviated addresses, missing fields, formatting drift), and keeps the hidden
map of which record belongs to which entity. Every method is then **scored against
that planted truth**, so the numbers are earned, not asserted.

Built from scratch on a 2-CPU / 8 GB Codespace: numpy, pandas, scikit-learn. No GPU,
no API key, no login. `rapidfuzz`, `recordlinkage` and optional `splink` appear only
as cross-checks on the from-scratch code.

---

## The result in one table

Four methods, same planted population (2,708 records, **1,200 true entities**, 2,502
true duplicate pairs). Pairs scored precision / recall / F1 against the hidden truth;
entities counted after clustering; comparisons counted to show the cost.

| Method | Precision | Recall | F1 | Resolved entities | Pair comparisons |
|---|---:|---:|---:|---:|---:|
| Exact match | 0.994 | 0.200 | 0.333 | **2,270** | 0 (hash) |
| Normalize only | 0.647 | 0.489 | 0.557 | 1,616 | 0 (hash) |
| All-pairs fuzzy | 0.961 | 0.938 | 0.949 | 1,248 | **3,665,278** |
| **Full pipeline** | **0.985** | **0.940** | **0.962** | **1,258** | **57,210** |

Read it as the whole thesis:

- **Exact match** is nearly always right when it fires (0.994 precision) but fires
  almost never (0.200 recall). It reports 2,270 customers against a true 1,200: the
  count is inflated by 89%.
- **Normalize only** (lowercase, trim, standardize) helps and is still not a solution.
- **All-pairs fuzzy** is accurate but costs 3.67M comparisons. It is the precision
  anchor, not the answer: it does not scale.
- **The full pipeline** (normalize -> block -> score -> cluster) matches all-pairs
  quality at **~64x fewer comparisons** and recovers 1,258 entities against 1,200 true.

![Exact match inflates the customer count](outputs/figures/fig01_count_inflation.png)

![The arena: precision, recall, F1 by method](outputs/figures/fig13_arena_metrics.png)

---

## The pipeline

    NORMALIZE  ->  BLOCK  ->  SCORE pairs  ->  CLUSTER into entities

1. **Normalize** (`src/resolve/normalize.py`): lowercase, trim, standardize phone /
   postcode, parse and reorder names, canonicalize street types. A precondition, not a
   fix on its own.
2. **Block** (`src/resolve/blocking.py`): partition records into candidate buckets by
   blocking key and sorted-neighbourhood windows (Soundex from scratch), so only
   plausible pairs are ever scored. **Blocking sets the ceiling**: a true pair dropped
   here can never be recovered, so we measure both comparison reduction (0.984) and
   candidate recall (0.93), and use multi-pass blocking (a union of keys) to lift it.
3. **Score pairs** (`src/resolve/pair_score.py`): a match is a weighing of several weak
   signals, not one string compare. From-scratch similarities (Jaro-Winkler,
   Levenshtein, Jaccard, date closeness) feed a rule-based score, Fellegi-Sunter
   probabilistic weights (unsupervised EM), and an optional learned classifier.
4. **Cluster** (`src/resolve/cluster.py`): connected components over matched pairs
   (union-find). If A~B and B~C then all three are one entity, even if A~C scored low.
   Pair-by-pair merging is order-dependent and inconsistent; the output is **clusters,
   not pairs**, each with a stable resolved entity id.

![Blocking cuts the quadratic wall](outputs/figures/fig15_arena_comparisons.png)

A merge is costly and hard to undo, so the pipeline leans to **precision** and
**withholds** a pair it cannot establish with enough confidence. The arena reports both
error directions, never a single F1 in isolation.

---

## Quickstart

```bash
make setup       # installs uv if missing, uv sync --all-extras, registers the kernel
make generate    # plant entities + corrupt into records + ground truth -> data/
make resolve     # run the full pipeline and the arena -> outputs/
make notebooks   # execute all six notebooks in place (under 4 min each)
make run         # Streamlit app: corruption lab, pair explorer, arena, threshold dial
make ci          # lint + guardrails + test (run before calling a change done)
```

Everything random is seeded from `config/settings.yaml`, so the same seed reproduces
the same population, the same corruption, and the same metrics. Blocking recall, pair
F1, and the recovered-vs-true count are all asserted against the planted truth.

---

## The notebooks (the narrative arc)

Run them in order; each is under 4 minutes on 2 cores.

1. **`01_the_duplicate_problem`** - plant entities, corrupt into records, run
   exact-match dedupe, reveal against truth how many duplicates it missed and how
   inflated the count is.
2. **`02_blocking_the_quadratic_wall`** - the all-pairs comparison count explodes with
   table size; introduce blocking and measure both reduction and candidate recall.
3. **`03_scoring_the_pairs`** - build the similarity functions from scratch, combine
   into a match score (rules + Fellegi-Sunter), plot the precision-recall tradeoff.
4. **`04_clustering_into_entities`** - show pair-by-pair merging is order-dependent,
   then resolve with connected components so transitivity holds.
5. **`05_the_arena`** - the showpiece: exact / normalize-only / all-pairs / full
   pipeline on pair P/R/F1, recovered-vs-true entities, and the comparison blowup.
6. **`06_what_to_actually_do`** - the honest framework and when exact match is genuinely
   enough; ship the generator and pipeline so you can resolve your own records.

Notebooks write every figure to `outputs/figures/` as PNG (18 in total) and every
textual / numerical result to `outputs/tables/` as JSON, so the artifacts travel with
the article.

---

## Repository layout

    config/settings.yaml          every tunable knob: #entities, dupes-per-entity,
                                  corruption rates, blocking keys, thresholds, seeds
    src/config.py                 typed pydantic-settings model that reads the YAML
    src/generate/entities.py      the true underlying population
    src/generate/corrupt.py       realistic corruptions + ground-truth record->entity map
    src/resolve/normalize.py      cleaning / standardization
    src/resolve/blocking.py       candidate generation (keys, sorted-neighbourhood). NEVER all-pairs
    src/resolve/similarity.py     Jaro-Winkler, Levenshtein, Jaccard, date closeness. FROM SCRATCH
    src/resolve/pair_score.py     rules + Fellegi-Sunter + optional classifier
    src/resolve/cluster.py        connected components / transitive closure -> entities
    src/evaluation/pairwise.py    pair precision / recall / F1 vs planted truth
    src/evaluation/cluster_metrics.py  cluster quality + recovered-vs-true count
    src/evaluation/comparison.py  the arena harness across methods (`make resolve`)
    src/visualisation.py          shared matplotlib helpers for notebooks and app
    app/streamlit_app.py          corruption lab, pair explorer, arena, threshold dial
    notebooks/01..06              the narrative arc above
    tests/                        behaviour tests vs planted truth
    outputs/figures/              18 PNG figures   |   outputs/tables/   JSON results

---

## Related projects

Siblings in the same from-scratch, measured-against-truth style
([github.com/Dima806](https://github.com/Dima806)):

- [semantic_duplication_101](https://github.com/Dima806/semantic_duplication_101) -
  the direct sibling: it resolves duplicate **code**; this resolves duplicate **records**.
- [distance_arena](https://github.com/Dima806/distance_arena) - the string and set
  distance / similarity measures (Jaccard, edit distance, cosine) that pair scoring weighs.
- [clustering_arena](https://github.com/Dima806/clustering_arena) - clustering
  algorithms compared; resolution ends in a clustering step.
- [retrieval_arena](https://github.com/Dima806/retrieval_arena) - TF-IDF / BM25 / dense
  / rerank retrieval: candidate generation, the retrieval cousin of blocking.
- [text_cleaning_arena](https://github.com/Dima806/text_cleaning_arena) - a
  text-preprocessing benchmark: the normalization step, studied on its own.
- [vector_search_101](https://github.com/Dima806/vector_search_101) - approximate
  nearest-neighbour search; embeddings are one more similarity signal for a pair.
- [embeddings_101](https://github.com/Dima806/embeddings_101) - embeddings from scratch,
  the representation behind an embedding similarity signal.
- [feature_store_101](https://github.com/Dima806/feature_store_101) - a feature store
  keys on a stable entity id; the resolved cluster id is that handoff.
- [lead_scoring_arena](https://github.com/Dima806/lead_scoring_arena) - a synthetic
  sales funnel: a customer counted twice breaks every per-customer metric downstream.

---

## Data and ethics

Primarily synthetic with planted identity, because honest scoring needs to know which
records are truly the same entity (real data never hands you that). Corruptions are
drawn from documented real patterns with tunable rates. Nothing is scraped; no API key,
login, or registration is ever used. Resolving people is sensitive: this uses only
synthetic data, treats resolved ids as internal joins, and never targets a real
individual.
