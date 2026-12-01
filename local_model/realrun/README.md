# FVS Execution Engine
### CS 594 — Aryan's Component | Member 2

> **"Probe & Route" Vector Search Middleware for PathVQA**
> 
> A PL/pgSQL cursor engine that prevents PostgreSQL HNSW index thrashing
> via mid-flight I/O monitoring and hot-swap to sequential scan.

---

## Project Structure

```
fvs_engine/
├── config.py                          # Central configuration (DB, table, params)
├── requirements.txt                   # Python dependencies
│
├── sql/
│   ├── schema.sql                     # PostgreSQL schema (run once)
│   └── fvs_engine_function.sql        # PL/pgSQL fvs_search() function
│
├── phase1_oracle/
│   ├── load_dataset.py                # Load PathVQA + generate embeddings
│   ├── oracle_baseline.py             # Baseline benchmarker + Planner Regret
│   └── planner_regret_viz.py          # Deep-dive Planner Regret plots
│
├── phase2_plpgsql/
│   └── cursor_sandbox.py             # Test cursor loop with hardcoded budget
│
├── phase3_bailout/
│   ├── fvs_engine.py                  # Live bailout + hot-swap engine
│   └── budget_bridge.py              # Interface to Pranay's GBDT estimator
│
├── phase4_benchmark/
│   └── run_benchmark.py              # End-to-end benchmark + all paper plots
│
├── utils/
│   └── buffer_monitor.py             # Real-time pg_buffercache watcher
│
├── data/
│   └── query_vectors.npy             # (generated) query vectors for testing
│
└── results/
    ├── phase1_oracle_baseline.csv    # (generated) oracle telemetry
    ├── phase2_cursor_sandbox.csv     # (generated) cursor sandbox telemetry
    ├── phase3_<variant>.csv          # (generated) one per engine variant
    ├── phase4_summary.csv            # (generated) per-approach totals vs planner
    ├── phase4_by_cell.csv            # (generated) per approach × cell
    └── plots/                        # (generated) all paper figures
        ├── fig0_*.png                 # Phase 1 regret deep-dive (planner_regret_viz.py)
        ├── fig1_pages_by_cell.png
        ├── fig2_totals_vs_planner.png
        ├── fig3_guard_ablation.png
        ├── fig4_latency_cdf.png
        ├── fig5_recall.png
        └── fig6_tradeoff_hard_cell.png
```

---

## Prerequisites

### 1. PostgreSQL + pgvector

```bash
# macOS
brew install postgresql@16
brew install pgvector

# Start PostgreSQL
brew services start postgresql@16

# Create the database
createdb pathvqa
```

### 2. Enable Extensions

```sql
-- Connect to the pathvqa DB
psql -U postgres -d pathvqa

-- Install extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_buffercache;
```

### 3. Python Dependencies

```bash
cd fvs_engine/
pip install -r requirements.txt
```

---

## Setup

### Step 1 — Deploy the Schema

```bash
psql -U postgres -d pathvqa -f sql/schema.sql
```

### Step 2 — Deploy the PL/pgSQL Function

```bash
psql -U postgres -d pathvqa -f sql/fvs_engine_function.sql
```

### Step 3 — Configure Connection

Copy `.env.example` to `.env` and edit:

```bash
cp .env.example .env
```

```ini
PG_HOST=localhost
PG_PORT=5432
PG_DB=pathvqa
PG_USER=postgres
PG_PASSWORD=
```

---

## Running the Phases

### Phase 1A — Load Data

```bash
# Using real PathVQA dataset:
python phase1_oracle/load_dataset.py --data-dir /path/to/pathvqa/ --model clip

# Dry-run with synthetic data (50K rows, clustered like real embeddings):
python phase1_oracle/load_dataset.py --synthetic --rows 50000 --replace
```

`--replace` empties the table first (without it rows are appended, and the
table has no unique key, so reloading duplicates data). Synthetic embeddings
are **clustered** (100 clusters on a 32-d latent subspace) by default; pass
`--uniform` for isotropic random vectors — the HNSW worst case (recall ≈ 0.19
vs ≈ 0.95 clustered), useful only as a stress test.

### Phase 1A' — Filtered Workload (label interference)

```bash
python phase1_oracle/generate_workload.py   # 600 entries, ~20 s
```

Each workload entry is a filtered query: `WHERE fvs_tags @> filter_tags`.
Matching rows are sampled by distance rank to the query (method of Lu et al.,
SIGMOD'26 §4.2). Negative correlation means the query's neighbourhood contains
no matches, the case where HNSW thrashes. There are two kinds of entry:

| Kind | Entries | Filter | What the planner sees |
|---|---|---|---|
| `single` | 450 = 50 queries × {1, 10, 50}% × 3 correlations | one tag | Accurate selectivity, so it picks a sensible plan |
| `conjunction` | 150 = 50 queries × 1% × 3 correlations | two tags, each on 30% of rows, overlapping only on the 1% match set | Assumes independence: estimates 30% × 30% = 9%, so it picks HNSW and thrashes on negative |

The conjunction entries are the **hard-to-estimate workload**. They model
multi-attribute filters with correlated attributes, where PostgreSQL's
independence assumption breaks. Exports `data/workload.csv` (with `kind`
and `filter_tags`) and `data/workload_vectors.npy` for the probe. Phases
1B–4 run this workload automatically when it exists. Pass `--no-conjunction`
to generate the single-tag entries only.

### Phase 1B — Oracle Baseline

```bash
# Run 200 queries across all 3 planner modes
python phase1_oracle/oracle_baseline.py --queries 200 --k 10

# With negative-correlation injection (simulates label interference):
python phase1_oracle/oracle_baseline.py --queries 200 --k 10 --inject-nc
```

Modes: `normal` (stock PostgreSQL), `force_index`, `force_seqscan`,
`force_prefilter`, plus **pgvector's own controls** layered on the planner's
choice. These are the alternatives a DBA could use instead of the engine:
`pgv_cap1000/2000/5000` (`hnsw.max_scan_tuples`: the scan gives up after N
tuples, which caps thrashing but can return fewer than K rows) and
`pgv_relaxed` (`hnsw.iterative_scan = relaxed_order`).

**Output:** `results/phase1_oracle_baseline.csv`

**Planner Regret** is reported two ways:

| Definition | Formula | What it measures |
|---|---|---|
| Pitch (original) | forced index − forced seqscan | How much worse the index is than a full scan. Compares two *forced* plans, so it shows "regret" even where PostgreSQL never picks the index |
| **vs best plan** | PostgreSQL's choice − cheapest of {index, seqscan, pre-filter} | What PostgreSQL loses by choosing wrong. 0 = it picked the best plan |

On the current workload, regret vs the best plan is 0 in most cells. It is
concentrated where PostgreSQL misjudges the filter: two-tag 1% negative
(25,883 pages per query) and none (2,243), and single-tag 1% positive (1,323).
In total that's 1.47M pages, 57% of what PostgreSQL reads. Phase 4 reports the
same "regret vs best plan" for every approach. For the pgvector caps, read it
together with recall: returning fewer rows is cheaper than any complete plan.

### Phase 2 — Cursor Sandbox

```bash
# Test cursor loop with hardcoded 500-page budget
python phase2_plpgsql/cursor_sandbox.py --queries 20 --budget 500 --batch 2
```

**Output:** `results/phase2_cursor_sandbox.csv`

Add `--no-scan-guard` to disable the in-scan budget guard (see below) and use
only the between-batch checkpoints — the ablation baseline.

### How the budget is enforced (two kill switches)

1. **Between batches** — after every `--batch` rows, `fvs_search()` reads the
   backend's page counter and bails out if over budget.
2. **Inside the scan** — `fvs_guard_filter()` is the cursor's whole `WHERE`
   clause: a budget check, then the tag filter. It runs on *every* candidate
   tuple pgvector produces (including ones the filter rejects). Over budget,
   it raises `FVS01`; `fvs_search()` catches it and hot-swaps. This is needed
   because pgvector can't return a row until one passes the filter: with a
   negatively correlated filter a single FETCH reads 20K+ pages, so check (1)
   alone fires far too late. It's a plain SQL expression that the planner
   inlines, so it costs ~3% on a heavy scan and ~0.05 ms on an easy one.

**Skipping HNSW (the "route" half).** A budget of `0` skips the index and runs
the fallback directly. The budget bridge maps any predicted budget below
`config.SKIP_HNSW_BELOW_PAGES` (≈ one HNSW descent, ~600 pages here) to `0`,
since the index can't finish within it. So the model can trigger a skip just
by predicting a small budget.

Each fallback row reports `source` = `seqscan` or `prefilter` (the plan the
planner actually chose) and `reroute` = `skip_hnsw`, `budget_in_scan`,
`budget_between_batches` or `exhausted`.

### Phase 3 — Live FVS Engine

Each run is a named **variant** and writes `results/phase3_<variant>.csv`.

```bash
# Fixed budget for every query (no ML), guard on / off (ablation):
python phase3_bailout/fvs_engine.py --queries 450 --budget-source fixed --budget 3000
python phase3_bailout/fvs_engine.py --queries 450 --budget-source fixed --budget 3000 --no-scan-guard

# UPPER BOUNDS (budgets read from the measured Phase 1 costs; not learned results):
python phase3_bailout/fvs_engine.py --queries 450 --budget-source oracle-budget  # perfect budget
python phase3_bailout/fvs_engine.py --queries 450 --budget-source oracle-route   # perfect routing

# No-ML baseline: budget = PostgreSQL's own EXPLAIN cost estimate for the fallback
python phase3_bailout/fvs_engine.py --queries 450 --budget-source planner-estimate

# Pranay's GBDT model:
python phase3_bailout/fvs_engine.py --queries 450 --budget-model data/gbdt_budget.pkl
```

`planner-estimate` uses PostgreSQL's cost unit (one sequential page) as pages,
uncalibrated. It inherits the planner's errors: about 2.9× too high on two-tag
filters (the selectivity misestimate), and 3–12× too low on single-tag
filters, because the cost model ignores fetching each matching row's vector
from TOAST storage. `oracle-budget` sets each query's budget to its true cheapest-fallback cost
(the ski-rental budget). `oracle-route` skips HNSW whenever the fallback is
cheaper, else gives an unlimited budget. Together they bracket what a
budget model can achieve.

### Phase 4 — Full Benchmark + Paper Figures

**Latency comes from the timing harness.** Phases 1 and 3 time each query
once, in separate runs with different cache states, so their latencies can't
be compared. Page counts are deterministic and fine. The harness runs every
approach on each query under the same conditions: 1 warm-up, then 5 timed
repetitions in a freshly shuffled order. It reports the per-query median,
plus a paired comparison against stock PostgreSQL with a bootstrap 95% CI.
This is warm-cache latency; cold-cache (disk) latency is not measured.

```bash
python phase4_benchmark/timing_harness.py                 # ~4 min: 450 queries x 5 reps
python phase4_benchmark/timing_harness.py --analyse-only  # re-print from timing_runs.csv
```

Then:

```bash
python phase4_benchmark/run_benchmark.py --plots-only          # from existing CSVs
python phase4_benchmark/run_benchmark.py --full --queries 450  # rerun Phase 1 + all Phase 3 variants
```

Compares every Phase 3 variant against **stock PostgreSQL** (the planner's own
choice), plus forced-index and best-exact-plan baselines.

**Output:** `results/timing_summary.csv` (paired latency vs the planner, with
CIs), `results/timing_by_cell.csv`, `results/phase4_summary.csv`,
`results/phase4_by_cell.csv`, and
`results/plots/`:

| Figure | Shows |
|---|---|
| `fig1_pages_by_cell.png` | Mean pages per query in each selectivity × correlation cell |
| `fig2_totals_vs_planner.png` | Total pages and mean latency per approach vs the planner |
| `fig3_guard_ablation.png` | In-scan guard on vs off (negative-correlation cells) |
| `fig4_latency_cdf.png` | Latency distribution |
| `fig5_recall.png` | Recall@10 per approach |
| `fig6_tradeoff_hard_cell.png` | Pages vs recall on two-tag 1% negative filters. The pgvector scan cap saves pages there by returning fewer than K rows |

---

### Phase 4' — Sensitivity Checks

```bash
python phase4_benchmark/sensitivity.py              # ~6 min; restores the default workload at the end
python phase4_benchmark/sensitivity.py --plots-only
```

Varies one setting at a time on the two-tag queries:
- tag frequency: 20, 30 and 40%
- overlap: 0.5, 1, 2 and 5%
- K: 10 and 50
- random seed: 42 and 7
- index rebuild: three builds with the same settings

Measures pages and recall per approach. The rebuild check exists because
pgvector's HNSW build is random: per-query pages vary between builds, so it
gives the noise floor.

**Output:** `results/sensitivity_runs.csv`, `results/sensitivity_summary.csv`,
`results/plots/fig7_sensitivity.png`.

**Findings (two-tag, negative correlation):**
- **Stable:** tag frequency, K, seed and rebuild all move cell means by under
  1–2%, except where noted. The engine beats PostgreSQL throughout, at full
  recall, while the 2K pgvector cap keeps recall at 0.03–0.14.
- **Overlap is the limit:** as the filter gets less selective, the index
  thrashes less. At 5% overlap PostgreSQL reads 10.4K pages. The engine with a
  perfect *budget* reads 15.2K, because try-then-switch costs up to 2× the best
  plan. Only perfect *routing* (9.3K) still wins. A budget alone helps when
  thrashing is severe (≤ 2% overlap here); beyond that, you need routing.
- **Physical row order matters:** the generator now rewrites the table sorted
  by id (`CLUSTER`), so layouts are reproducible. Switching to that layout
  moved easy-cell page counts by up to +50% and cut the PostgreSQL-estimated
  budget's overall gain from −10.6% to −2.0% pages. That no-ML budget is
  brittle near its threshold.

## Diagnostic Tools

### Live Buffer Monitor (run in separate terminal)

```bash
python utils/buffer_monitor.py --interval 1.0 --table pathvqa
```

Prints real-time pg_buffercache stats so you can watch I/O thrashing happen.

### Planner Regret Deep-Dive

```bash
python phase1_oracle/planner_regret_viz.py
```

---

## Key SQL Queries (manual testing)

```sql
-- Check HNSW index exists
\d pathvqa_hnsw_idx

-- Run one FVS search manually (k=10, budget=300 pages, batch=50)
SELECT rank, id, distance, source, pages_at_fetch
FROM fvs_search('[0.1, 0.2, ...]'::vector, 10, 300, 50);
-- args: vector, k, budget (0 = skip HNSW), batch, filter tag (NULL), in-scan guard (TRUE)

-- Verify the fvs_search() cursor walks the HNSW index
-- (expect "Index Scan using pathvqa_hnsw_idx")
SELECT * FROM fvs_cursor_plan('[0.1, 0.2, ...]'::vector);

-- Show the guarded cursor plan (Filter: one inlined CASE, budget test before fvs_tags)
SELECT * FROM fvs_cursor_plan('[0.1, 0.2, ...]'::vector, 17, TRUE);

-- Pages read by THIS session for pathvqa + indexes + TOAST (take deltas)
SELECT fvs_pages_read_by_backend();

-- Count buffer pages for pathvqa (cache residency only, not pages read)
SELECT COUNT(*) FROM pg_buffercache bc
JOIN pg_class pc ON bc.relfilenode = pc.relfilenode
WHERE pc.relname = 'pathvqa';

-- View all telemetry logs
SELECT * FROM fvs_query_log ORDER BY ran_at DESC LIMIT 20;

-- Force HNSW index (for Oracle baseline)
SET enable_seqscan = OFF;
SELECT id FROM pathvqa ORDER BY embedding <=> '[...]'::vector LIMIT 10;
```

---

## Integration with Pranay (Member 1)

| What Pranay gives Aryan | Format | Where it's used |
|---|---|---|
| Trained GBDT model | `.pkl` (sklearn/LightGBM Pipeline) | `--budget-model` flag in Phase 3 |
| Feature schema | Python dict / README | `budget_bridge.py::extract_features()` |
| Phase 1 training data | Aryan's oracle CSV | Pranay trains his GBDT on this |

**Data flow:**
```
Aryan Phase 1 CSV  →  Pranay trains GBDT  →  Pranay gives .pkl
                                                      ↓
Aryan Phase 3 engine reads .pkl via budget_bridge.py::GBDTBudgetBridge
```

---

## Paper Claims This Code Proves

1. **Planner Regret is real** — Oracle baseline shows HNSW index causes more I/O thrashing than seqscan on negatively-correlated PathVQA data.
2. **FVS engine successfully bails out** — Phase 3 logs show cursor closure events at the budget boundary.
3. **Hot-swap preserves correctness** — Recall@K stays within acceptable range despite mid-flight engine switch.
4. **I/O savings are significant** — Page read counts drop substantially when FVS engine bails out vs letting HNSW run wild.

---

*FVS Execution Engine — CS 594 Research Project*  
*Aryan (Member 2) | University of Illinois Chicago*

