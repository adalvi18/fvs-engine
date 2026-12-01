# SPEC: interfaces, definitions, protocol

This is the contract between the Estimator and the Planner, and the definitions the report
uses. If you change anything here, change the code and tell the other person.

## 1. The table

`items(id int pk, embedding vector(512), cluster_id smallint, age_bucket smallint, study_id int)`

- `age_bucket` 0..99. The filter is `age_bucket < filter_max`, so `filter_max = 10` is a 10%
  selectivity. The valid rows are whole k-means clusters (plus at most one cut cluster at the
  boundary). `study_id` is random and unused.
- `embedding` is stored inline (`STORAGE PLAIN`), about 3 rows per 8KB page.
- Indexes: `items_hnsw` (m = 16, ef_construction = 64, `vector_l2_ops`) and `items_age_idx`
  (B-tree on `age_bucket`). Index names are used by `pages_accessed()`, do not rename.

## 2. SQL functions

`probe()` reads the HNSW index through an unfiltered cursor and checks the filter after each
FETCH, on purpose: its features need the raw mix of valid and invalid candidates to tell an
easy query from a hard one. `trace_search()` and `adaptive_vector_search()` instead push
`age_bucket < filter_max` into the cursor's WHERE clause through `guard_filter()`, so every
row they fetch has already passed the filter (`rows_fetched` and the old `valid_found` are
the same column now). For `adaptive_vector_search` with `budget_unit = 'pages'`, the same
`guard_filter()` call also carries the page budget, so a hopeless query can be caught
mid-FETCH instead of only between batches.

| Function | Purpose |
| --- | --- |
| `pages_accessed()` | Pages touched so far in this transaction (table, HNSW, B-tree, TOAST). Take differences. |
| `set_search_params()` | The one place for `hnsw.iterative_scan` and `hnsw.max_scan_tuples` |
| `guard_filter(heap_oid, hnsw_oid, start, budget, age_bucket, filter_max)` | The cursor's WHERE clause for `trace_search`/`adaptive_vector_search`: raises (SQLSTATE `VD001`) if pages since `start` exceed `budget` (`budget <= 0` disables this), else applies the filter. Single-SELECT SQL, no FROM, so the planner inlines it into the scan. |
| `probe(q, filter_max, n=50)` | First n neighbors, unfiltered cursor: `(rank, item_id, distance, valid)` |
| `trace_search(q, k, filter_max, batch_size=50, max_rows=20000)` | One row per batch, filtered cursor, budget disabled: `batch_no, rows_fetched, valid_found, pages, elapsed_ms, topk_ids, topk_dists` (cumulative; `rows_fetched == valid_found`) |
| `prefilter_search(q, k, filter_max)` | Plan B: filter first, exact sort. `(item_id, distance)` |
| `adaptive_vector_search(q, k, filter_max, budget, fetch_cap, batch_size=50, budget_unit='pages', max_rows=20000)` | The method. Returns `(item_id, distance)`, k best valid rows |

Stats side channel, read in the same transaction after the call:
`vduo.pages`, `vduo.pages_at_bailout`, `vduo.rows_fetched`, `vduo.batches`, `vduo.bailed` (`t`/`f`).

Adaptive loop, per batch of `batch_size` fetched rows (every fetched row is already valid):

1. if `rows_fetched >= fetch_cap` and `rows_fetched >= k`: stop, return the HNSW result
2. else if `used > budget` (checked between batches, and for `budget_unit = 'pages'` also
   inside the scan through `guard_filter()`), or the cursor is exhausted, or
   `rows_fetched >= max_rows`: close the cursor and return `prefilter_search(...)`

`used` is pages since the call started (`budget_unit = 'pages'`) or `rows_fetched`
(`'rows'`, the NDC-style proxy, counted exactly between batches either way, so the in-scan
guard only matters for the `'pages'` unit).

## 3. Artifacts (`data/artifacts/`, not committed)

| File | Made by | Content |
| --- | --- | --- |
| `table_vectors.npy`, `table_age.npy`, `table_cluster.npy` | make_data | what is in the table (for exact ground truth) |
| `query_vecs.npy`, `query_groups.npy` | make_data | query pool and its group ids |
| `selectivity.json` | make_data | target selectivity -> `filter_max` and actual share |
| `queries.parquet` | make_queries | `qid, qidx, group, split, selectivity, filter_max, correlation, local_sel` |
| `runs.parquet` | oracle | `qid, path, ms, pages, recall, n_rows` for every non-adaptive path |
| `traces.parquet` | oracle | `qid, batch_no, rows_fetched, valid_found, pages, elapsed_ms, recall` |
| `features.parquet` | estimator.features | `qid` + 15 feature columns + `probe_ms` |
| `labels.parquet` | estimator.labels | `qid, reached, label_pages, label_rows` |
| `models.joblib` | estimator.train | dict: `pages_l2, pages_quantile, rows_l2, rows_quantile` |
| `calibration.json`, `calibration_grid.csv` | estimator.calibrate | chosen margins per variant, unit, filter_max and predicted-cost bucket |
| `adaptive_runs.parquet` | harness.run_adaptive | same columns as runs + `bailed` |
| `results.csv`, `phase_map*.csv/png` | eval | report tables and figures |

Paths in `runs.parquet`: `native_default` (planner free, iterative scan on),
`hnsw_post_ef40`, `hnsw_post_ef200` (forced HNSW, post-filter, iterative scan off),
`prefilter`.

## 4. Definitions

- **Selectivity** s: share of table rows passing the filter. Levels: 1%, 10%, 50%.
- **Local selectivity** of a query: share of its 100 exact nearest rows that pass.
- **Correlation label:** positive if local >= min(2s, 0.9); negative if local <= 0.5s;
  other queries are dropped. Measured, not assumed.
- **Recall@k:** `|found ∩ true| / k`, true = exact top-k among rows that pass the filter.
- **Target:** k = 10, recall 0.95.
- **Cost label (pages):** pages accessed at the first batch of the trace where recall >= target.
  **Rows label:** rows fetched at that batch. If never reached, the last batch is used and
  `reached = False`.
- **Oracle:** for a query, the fastest non-adaptive path with recall >= target.
- **Regret:** a method's latency minus the Oracle's latency for the same query.
- **Violation rate:** share of queries with recall below the target. This is probabilistic,
  report it, never claim a guarantee.
- **Margin:** multiplier on a prediction. `budget = predicted_pages * budget_margin`,
  `fetch_cap = predicted_rows * cap_margin`.

## 5. Experiments

Research questions and the output that answers each:

| RQ | Question | Output |
| --- | --- | --- |
| RQ1 | Where does HNSW post-filtering collapse? | `phase_map*.png` (pages and recall per selectivity x correlation) |
| RQ2 | Does the bailout cut regret versus native pgvector? | `results.csv`: `adaptive_pages_*` vs `native_default` |
| RQ3 | Does learned stopping cut work at the recall target, and does the quantile loss lower the violation rate? | `results.csv`: `stop_only_*`, `_l2` vs `_quantile` |
| RQ4 | Does a page budget beat a distance-computation (NDC-style) budget inside PostgreSQL? | `results.csv`: `adaptive_pages_*` vs `adaptive_rows_*` |

Baselines: `native_default`, `hnsw_post_ef40`, `hnsw_post_ef200`, `prefilter`, the NDC-style
`adaptive_rows_*`, and the Oracle. Ablations: bailout only, stop only, both; l2 vs quantile;
pages vs rows budget; probe size.

Measurement protocol: each timed run is repeated `search.repeats` times and the median kept.
Pages come from the first run. Cache is warm (same machine state for all methods). Latency and
pages of the adaptive methods include the probe.

## 6. Improvement loop

1. Train with defaults (`make train`).
2. Check validation metrics, then calibrate margins (`make calibrate`).
3. Look at where the simulated or real runs go wrong, by setting and correlation:

| Symptom | Likely cause | Try |
| --- | --- | --- |
| Many queries below the recall target | budget or cap too small | raise margins, use the quantile variant |
| Recall fine but pages high | budget or cap too large | lower margins, add features that separate easy from hard |
| Bailouts on queries that would have finished | cost underestimated | add features (queue-like ratios, gap), larger probe |
| Bailout too late, regret high | budget too loose or probe too small | tighten margin, probe more rows |
| Fallback is slow | prefilter costly at this selectivity | cap the budget at the fallback cost, or route straight to the fallback when predicted HNSW cost exceeds it |
| Good on positive, bad on negative | unbalanced training data | rebalance or train per regime |
| Noisy predictions | too little data | more training queries |

4. Change ONE thing, retrain, recalibrate, compare on val. Note the result in `docs/RESULTS.md`.
5. Only when done, run on test once.

## 7. Known limitations and decisions (state them in the report)

- Semi-synthetic data: real PLIP embeddings of unique PathVQA images, scaled up by jittered
  copies, synthetic cluster-based age buckets.
- Vectors are stored inline (`STORAGE PLAIN`). With the default storage a 512-d vector is
  moved to TOAST and the page behaviour changes.
- NDC proxy: pgvector does not expose distance computation counts, so the NDC-style budget
  counts rows fetched from the cursor. In this schema rows and pages correlate closely
  (fixed row size, no TOAST), so this is a better proxy here than it would be in general.
- The probe and the adaptive function both fetch the first batch separately (double cost,
  see CLAUDE.md task 8).
- `label_pages` is read at batch boundaries (`batch_size` valid rows per batch now that the
  cursor filters in-scan). At low selectivity under negative correlation, one batch can span
  many more internal candidates than at higher selectivity, so the label can overshoot the
  true recall-reaching point by more in that regime. The per-candidate HNSW cost itself does
  not change; only where the label happens to sample it.
- `hnsw.max_scan_tuples` strongly changes pages per row. It is fixed in
  `set_search_params()` and must not differ between training and run time.
- The offline simulator uses trace timings that include logging overhead.
- `pg_stat_get_xact_blocks_fetched` counts accesses (hits and reads) per relation. It does not
  say whether a page came from disk or from the buffer cache.
