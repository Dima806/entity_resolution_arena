# Entity Resolution 101: You Have 1,200 Customers, Not 2,270

> Why GROUP BY email misses most duplicates, and how a four-step pipeline recovers them with 64 times fewer comparisons, measured against a planted truth.

I planted 1,200 people, let each of them sign up a few times, and ended up with 2,708 records. Then I ran the dedupe every team reaches for first, GROUP BY email. It reported 2,270 customers, having caught just one true duplicate in five.

You have seen that number: the "unique customers" count on the dashboard, the denominator under lifetime value and churn. It is almost always too high, because the same person sits in the table more than once: Bob and again Robert, a mistyped postcode, a shortened street. Each is one customer counted twice, and every per-customer metric is off.

Entity resolution (record linkage, or deduplication) decides which records refer to the same real person or business when no shared id ties them together. An entity is the real person; a record is one row that might refer to them, and one entity can appear as many records. The costly duplicates are the near-matches: a duplicate slips through because the small difference it carries already got past the signup form.

**Exact-match dedupe catches the duplicates that were never going to hurt you and misses the ones that do.**

To measure it, I built an arena where I set the truth myself: 1,200 entities (name, email, phone, address, date of birth), each appearing as one to four messy records (about a third just once), with the hidden record-to-entity map kept so I can score any method exactly. Every number is one seeded run (a fixed seed, so it reproduces) at corruption rates I chose; the shape of each gap matters more than the exact decimal.

![fig01_count_inflation.png](outputs/figures/fig01_count_inflation.png)

The true population is 1,200, but exact match on email reports 2,270. Those 1,070 extra counts are phantom: duplicate records of real people, split across groups and never merged.

## A population I corrupted on purpose

Honest scoring needs to know which records are truly the same, which real data never tells you, so the arena plants the answer. Every corruption copies a pattern from a real signup form.

![fig03_corruption_types.png](outputs/figures/fig03_corruption_types.png)

Typos in every field, formatting drift in phones and postcodes, abbreviated streets, nicknames, a maiden name swapped for a married one, reordered names, a second email, a blanked field. None of it is random: each is how a human or a careless import mangles a record while leaving it recognizable, which is why a plain string compare no longer agrees.

## What exact match actually catches

Exact match groups rows identical on one cleaned key: lowercase an email, trim stray spaces, and group every row that shares it. Fast, and almost never wrong when it fires.

![fig02_exact_found_vs_missed.png](outputs/figures/fig02_exact_found_vs_missed.png)

I score methods by pairs: two records of the same person are a true duplicate pair, and these 1,200 people make 2,502 of them. Of those, exact match recovers 501 and misses 2,001: 99.4 percent precision (the share of its matches that are real) against 20.0 percent recall (the share of true pairs it finds). Precision is the number people quote. Recall decides whether the count is right. A method that fires one time in five leaves four of every five duplicate pairs in the table.

## Comparing everything does not scale

The fix is to compare records by similarity instead of an exact key: score every pair, merge the close ones. On 2,708 records that is 3.67 million pairs, a few seconds; the trouble is how that number grows.

![fig04_quadratic_wall.png](outputs/figures/fig04_quadratic_wall.png)

All-pairs comparison is quadratic: double the rows, quadruple the work. Ten thousand records is 50 million pairs, a hundred thousand is 5 billion, a million is half a trillion. No trick beats that growth. All-pairs works only as a check on small data; a real table is too big to run it.

## Blocking, and the ceiling it sets

Blocking is the way out. Group records by a cheap key and only compare inside a group: surnames that sound alike plus a shared postcode, the same email name (the part before the @), a shared first and last initial. Most pairs never get scored.

![fig06_candidate_recall.png](outputs/figures/fig06_candidate_recall.png)

Blocking has two numbers to watch. One is the work removed: 98.4 percent of comparisons, from 3.67 million to about 57 thousand. The other is candidate recall, the share of true pairs that survive, and it bites: the sound-and-postcode key keeps 47 percent, the email key 73, the initials key 66. **Candidate recall is the ceiling the scoring step cannot beat, so it is the number to watch.** Block on several keys and take the union, and it climbs to 92.5 percent.

## A match is a weighing of weak signals

Inside the surviving pairs, no single field decides a match. I built the similarity measures from scratch. Two score how alike two short strings are: Levenshtein (edit distance, the fewest single-character edits, insert, delete or replace a letter, between them) and Jaro-Winkler (extra credit for a shared opening, so Jon and John score high). Multi-word fields compare by shared whole words (tokens), dates and numbers by closeness.

The fields are not equal. A matching postcode is strong evidence: each field scores 0 to 1, and true pairs average 0.93 there against 0.12 for non-duplicates. The first name is the weakest, and it surprises people: true duplicate pairs score slightly lower on it than non-duplicates do (0.76 against 0.81). Nicknames and abbreviations make one person's two records disagree, while blocking has already grouped strangers who share a first name. Weigh the fields together and the groups pull apart.

![fig08_score_histogram.png](outputs/figures/fig08_score_histogram.png)

The histogram plots each candidate pair by its combined score, and the two groups separate: true duplicate pairs near the top, non-duplicate pairs near the bottom. A probabilistic version (the Fellegi-Sunter model) can separate them further, learning each field's weight from the data without being told which pairs match.

## Choosing the threshold, and when to withhold

A threshold turns a score into a decision, and where you put it is a precision-versus-recall trade.

![fig09_pr_curve.png](outputs/figures/fig09_pr_curve.png)

Sweeping the threshold across the candidate pairs traces the trade. The best F1 (the balance of precision and recall) is about 0.95, at a threshold of 0.68. I set the live threshold higher, at 0.70, on purpose: a merge is costly and hard to undo. So the pipeline leans to precision and keeps a withhold band: scores below a low cutoff are non-matches, above a high cutoff matches, and the uncertain middle is held rather than merged. If you cannot settle a pair, leave it unmerged.

## From pairs to entities

One trap is left. Matches come out as pairs, but one customer can span several records. If A matches B and B matches C, then A, B and C are one person, even if A and C never matched directly. The fix is transitive closure: picture each record as a dot and each match as a line, and every clump joined by lines is one entity. (That grouping is the clustering step, the connected components of the matches.) Merge pairs one at a time and the result depends on the order, which is no answer.

That 92.5 percent caps the scoring step, which only picks from the pairs blocking kept. Clustering comes later and can beat it: final recall reaches 94.0 percent, just past the ceiling, because a dropped pair A-C returns once A-B and B-C match. But closure spreads mistakes the same way, so a loose threshold is risky.

![fig10_chaining.png](outputs/figures/fig10_chaining.png)

Lower the threshold for a few more true pairs and you admit a few wrong ones, and one wrong link fuses two whole groups. Drop the cutoff to 0.55 and precision falls to 3 percent: closure welds unrelated people into a few hundred blobs, and at 0.45 the population collapses into a few dozen. Lowering the threshold costs more precision than it gains in recall, so it stays high.

Put the four steps together and the pipeline is small:

```python
def resolve(records, settings):
    records = normalize(records)                  # lowercase, parse names, standardize phone and postcode
    pairs   = block(records, settings)            # only compare records that share a cheap key
    scored  = score_pairs(records, pairs)         # weigh several weak signals into one match score
    matched = [p for p, s in scored if s >= settings.match_threshold]  # below this the uncertain band is withheld, not merged
    return connected_components(matched)          # A-B and B-C means A, B and C are one entity
```

Four steps, and one knob, the threshold, trading precision for recall.

## The arena

I scored four methods against the same population, each clustered the same way: exact match, normalize-only (grouping after cleaning), all-pairs fuzzy, and the full pipeline.

![fig13_arena_metrics.png](outputs/figures/fig13_arena_metrics.png)

Exact match lands at 0.33 F1, dragged down by 20 percent recall. Cleaning fields first helps, to 0.56, still not enough. All-pairs fuzzy reaches 0.95, and the full pipeline reaches 0.96 end-to-end after clustering (precision 0.985, recall 0.940), above the 0.95 the pre-clustering sweep reached, because clustering restores true pairs blocking dropped. A point apart is nothing to trust on one run, so call it a tie. On recovered customers: exact match reports 2,270 against the true 1,200, the pipeline 1,258, within about 5 percent.

That leaves cost.

![fig15_arena_comparisons.png](outputs/figures/fig15_arena_comparisons.png)

All-pairs scored 3.67 million comparisons; the pipeline scored 57 thousand for the same result. **The full pipeline matches all-pairs quality at about 64 times fewer comparisons**, because blocking throws away the pairs that were never going to match, mostly easy non-matches, so it costs little recall and can even lift precision. That runs on the two cores this arena used.

## What I would take away

- Exact-match dedupe has near-perfect precision but about 20 percent recall, so it leaves most near-matches in the count and inflates every per-customer number.
- Block before you score, measure candidate recall because blocking sets the ceiling, and block on several keys so one dropped pair does not cap the whole run.
- Weigh several weak signals into the score, pick the threshold from the cost you can carry, lean to precision, and resolve the matched pairs into whole entities with transitive closure.

These numbers come from one planted population where I knew every answer. On your own records the shape should hold, though your corruption mix and keys will move the exact numbers.

Disclosure: I used AI assistance to draft and edit this piece; the code, synthetic data and figures are my own work.

Code, notebooks and a small app:

https://github.com/Dima806/entity_resolution_arena

The same planted-truth method on duplicate code, not records:

https://github.com/Dima806/semantic_duplication_101

Where a resolved entity id is used downstream:

https://github.com/Dima806/feature_store_101

Tags: Data Science, Data Engineering, Machine Learning, Data Quality, Record Linkage

## References

1. Fellegi and Sunter, A Theory for Record Linkage (1969), Journal of the American Statistical Association
2. Winkler, Overview of Record Linkage and Current Research Directions (2006), US Census Bureau Research Report
3. Christen, Data Matching (2012), Springer
4. Papadakis, Skoutas, Thanos and Palpanas, Blocking and Filtering Techniques for Entity Resolution: A Survey (2020), ACM Computing Surveys
