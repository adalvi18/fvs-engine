# Project summary (Vector DUO)

## The problem

A filtered vector query asks for the closest items that also pass a condition, for example
"the 10 images most similar to this one, among patients over 60". pgvector finds close
vectors first and applies the filter afterwards. This works when the passing rows are close to
the query. When they are far away (negative correlation) the HNSW index keeps walking through
close rows that fail the filter. In PostgreSQL each step can touch another 8KB page, so the
query reads many pages and returns almost nothing useful. PostgreSQL picks its plan before it
runs and cannot change it.

## The idea

1. **Probe.** Look at the first 50 results and compute features (valid ratio, distances, pages).
2. **Predict.** Two LightGBM heads give a page budget and a row cap for this query.
3. **Execute.** A PL/pgSQL function runs the HNSW cursor in batches of 50 and counts pages.
4. **Stop or bail out.** Enough valid rows by the cap: return. Page budget exceeded: close the
   cursor and run the pre-filter exact scan.

## Roles

- **Estimator:** probe features, labels, the two heads (l2 and quantile loss), margin
  calibration, the offline simulator.
- **Planner:** data and index, the SQL functions, the Oracle harness (the Judge), baselines,
  the phase map.

## What comes from where

| Idea | Source |
| --- | --- |
| Early probe, cost model, filter-aware features, tolerance factor, log-space loss | E2E (KDD 2026) |
| Quantile loss for a conservative estimate, homing-phase probe | ANNiE (PVLDB 2026) |
| Why queries differ in difficulty | Steiner-hardness (PVLDB 2025) |
| Filtered iterative scan inside PostgreSQL | VBASE (OSDI 2023) |
| Page accesses dominate cost in a real database, NDC is an unreliable proxy | In-depth PostgreSQL study (SIGMOD 2026) |
| Page-based budget, mid-query bailout to pre-filter, regret against an Oracle | ours |

We did not find prior work that combines a page budget, a mid-query plan switch and
Oracle regret in PostgreSQL. One 2026 paper on cost-aware plan switching for hybrid
vector-relational queries (Scientific Reports) could not be opened, read it before presenting.

## Glossary

- **Page:** 8KB unit PostgreSQL reads and writes. A row can only be read through its page.
- **Selectivity:** share of rows that pass the filter. **Correlation:** whether the passing
  rows are near the query (positive) or far from it (negative).
- **Probe:** the first 50 neighbors fetched before the query is planned.
- **Batch:** the group of rows (50) the cursor returns per fetch.
- **Trace:** one logged row per batch: rows fetched, valid found, pages, time, best ids so far.
- **Oracle harness:** runs every path on every query, finds the true answer, picks the best path.
- **Regret:** our latency minus the best path's latency for the same query.
- **Bailout:** closing the HNSW cursor mid-query and running the pre-filter plan instead.
- **NDC:** number of distance computations, the cost measure of E2E and ANNiE.
