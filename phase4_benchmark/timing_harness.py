"""
Phase 4 — Latency Timing Harness
=================================
Fair latency comparison of every approach, measured under the SAME
conditions. Phases 1 and 3 time each query once, in separate runs, with the
buffer cache in different states, so their latencies can't be compared with
each other. Page counts are deterministic and fine; latencies are not.

Method
  For each workload query:
    1. Warm-up: run every approach once, untimed.
    2. --reps timed repetitions. In each, every approach runs once, in a
       freshly shuffled order (seeded), so no approach systematically
       inherits a cache warmed by the one before it.
  Each execution is one client round trip (execute + fetch the K ids), in
  its own transaction, exactly as in Phases 1 and 3.

  Per (query, approach): the median of the timed repetitions.
  Per approach: mean / median / p95 of those per-query medians, and a PAIRED
  comparison against stock PostgreSQL on the same queries: mean difference
  with a bootstrap 95% CI (resampling queries), and the share of queries
  where the approach was faster.

  Scope: warm-cache, steady-state latency. Cold-cache (disk) latency needs a
  server restart + OS cache purge per run and is not measured here.

Approaches (names match phase4_benchmark/run_benchmark.py)
  planner, force_index, force_seqscan, force_prefilter,
  pgv_cap1000, pgv_cap2000, pgv_cap5000, pgv_relaxed   (pgvector's own knobs)
  fvs:fixed3000, fvs:fixed3000_noguard, fvs:planner_estimate (no-ML budget),
  fvs:oracle_budget,
  fvs:oracle_budget_noguard, fvs:oracle_route   (+ fvs:model with --budget-model)
  oracle_* budgets are UPPER BOUNDS read from the Phase 1 CSV.

Outputs
  results/timing_runs.csv       raw: one row per (tag, approach, rep)
  results/timing_summary.csv    per approach, paired vs planner
  results/timing_by_cell.csv    per approach x (selectivity, correlation)

Usage
  python phase4_benchmark/timing_harness.py                  # 450 queries, 5 reps
  python phase4_benchmark/timing_harness.py --queries 90 --reps 3
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import numpy as np
import pandas as pd
import psycopg2

from phase1_oracle.oracle_baseline import set_planner_mode
from phase3_bailout.fvs_engine import (BudgetEstimator, FixedBudgetEstimator,
                                       OracleBudgetEstimator, PlannerEstimateBudgetEstimator)
from utils.workload import apply_hnsw_settings, filter_clause, load_workload, vec_to_pg_literal

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# approach name -> oracle_baseline planner mode (every Phase 1 mode; "normal"
# is called "planner" everywhere in Phase 4)
PLANNER_MODES = {("planner" if m == "normal" else m): m for m in config.ORACLE_FORCE_MODES}


def engine_variants(budget_model: str | None) -> dict:
    """approach name -> (budget estimator, in-scan guard on?)"""
    fixed = FixedBudgetEstimator(config.DEFAULT_IO_BUDGET_PAGES)
    v = {
        f"fvs:fixed{config.DEFAULT_IO_BUDGET_PAGES}":          (fixed, True),
        f"fvs:fixed{config.DEFAULT_IO_BUDGET_PAGES}_noguard":  (fixed, False),
        "fvs:planner_estimate":                                (PlannerEstimateBudgetEstimator(), True),
    }
    try:
        ob, orr = OracleBudgetEstimator("budget"), OracleBudgetEstimator("route")
        v.update({
            "fvs:oracle_budget":         (ob, True),
            "fvs:oracle_budget_noguard": (ob, False),
            "fvs:oracle_route":          (orr, True),
        })
    except FileNotFoundError:
        print("  ⚠  No Phase 1 CSV: skipping the oracle_* upper bounds")
    if budget_model:
        v["fvs:model"] = (BudgetEstimator(model_path=budget_model), True)
    return v


def time_one(conn, sql: str, args: tuple, mode: str | None) -> float:
    """One client round trip in its own transaction; returns ms."""
    with conn.cursor() as cur:
        apply_hnsw_settings(cur)
        if mode:
            set_planner_mode(cur, mode)
        t0 = time.perf_counter()
        cur.execute(sql, args)
        cur.fetchall()
        ms = (time.perf_counter() - t0) * 1000
    conn.rollback()
    return ms


def run_harness(num_queries: int, reps: int, k: int, batch: int, seed: int,
                budget_model: str | None) -> pd.DataFrame:
    conn = psycopg2.connect(**config.DB_CONFIG)
    conn.autocommit = False
    entries = load_workload(conn, limit=num_queries)
    variants = engine_variants(budget_model)
    rng = random.Random(seed)

    print(f"\n{'='*64}\n  FVS ENGINE — Phase 4 timing harness\n"
          f"  {len(entries)} queries x {len(PLANNER_MODES) + len(variants)} approaches "
          f"x (1 warm-up + {reps} timed reps), shuffled order, seed {seed}\n{'='*64}")

    out = RESULTS / "timing_runs.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "kind", "selectivity", "correlation", "approach", "rep", "latency_ms"])
        for qi, e in enumerate(entries):
            lit, tag, ftags = vec_to_pg_literal(e["vec"]), e["tag"], e["filter_tags"]
            ctx = {"tag": tag, "filter_tags": ftags, "k": k, "conn": conn}

            jobs = {}
            plain_sql = (f"SELECT {config.ID_COLUMN} FROM {config.TABLE_NAME} {filter_clause(ftags)} "
                         f"ORDER BY {config.VECTOR_COLUMN} <=> %s::vector LIMIT %s")
            for name, mode in PLANNER_MODES.items():
                jobs[name] = (plain_sql, (lit, k), mode)
            for name, (est, guard) in variants.items():
                budget = est.predict_budget(e["vec"], ctx)
                jobs[name] = ("SELECT id FROM fvs_search(%s::vector, %s, %s, %s, %s, %s)",
                              (lit, k, budget, batch, ftags, guard), None)

            names = list(jobs)
            for rep in range(reps + 1):            # rep 0 = warm-up (not recorded)
                rng.shuffle(names)
                for name in names:
                    sql, args, mode = jobs[name]
                    ms = time_one(conn, sql, args, mode)
                    if rep:
                        w.writerow([tag, e["kind"], e["selectivity"], e["correlation"], name, rep,
                                    round(ms, 4)])
            if (qi + 1) % 50 == 0 or qi + 1 == len(entries):
                f.flush()
                el = time.time() - t_start
                print(f"  {qi + 1}/{len(entries)} queries  ({el:.0f}s elapsed, "
                      f"~{el / (qi + 1) * (len(entries) - qi - 1):.0f}s left)")
    conn.close()
    print(f"  ✓ Raw timings: {out.relative_to(ROOT)}")
    return pd.read_csv(out)


# ─────────────────────────────────────────────────────────────────────────────
#  ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def per_query(runs: pd.DataFrame) -> pd.DataFrame:
    """Median over reps for each (tag, approach), plus best_exact."""
    keys = ["tag", "kind", "selectivity", "correlation"] if "kind" in runs else \
           ["tag", "selectivity", "correlation"]
    pq = (runs.groupby(keys + ["approach"])["latency_ms"]
              .median().reset_index())
    # best_exact = the exact plan that read fewer pages (Phase 1), at its timed latency
    oracle_path = ROOT / config.ORACLE_RESULTS_CSV
    if oracle_path.exists():
        o = pd.read_csv(oracle_path)
        ex = o[o["mode"].isin(["force_seqscan", "force_prefilter"])]
        pick = ex.loc[ex.groupby("tag")["pages_read"].idxmin(), ["tag", "mode"]]
        best = pq.merge(pick.rename(columns={"mode": "approach"}), on=["tag", "approach"])
        best["approach"] = "best_exact"
        pq = pd.concat([pq, best], ignore_index=True)
    return pq


def paired_vs_planner(pq: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    wide = pq.pivot_table(index="tag", columns="approach", values="latency_ms")
    rng = np.random.default_rng(seed)
    rows = []
    for a in wide.columns:
        x, ref = wide[a].values, wide["planner"].values
        ok = ~np.isnan(x) & ~np.isnan(ref)
        d = x[ok] - ref[ok]
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boot = d[idx].mean(axis=1)
        rows.append({
            "approach":              a,
            "queries":               int(ok.sum()),
            "mean_ms":               x[ok].mean(),
            "median_ms":             np.median(x[ok]),
            "p95_ms":                np.quantile(x[ok], 0.95),
            "mean_diff_vs_planner_ms": d.mean(),
            "ci95_low_ms":           np.quantile(boot, 0.025),
            "ci95_high_ms":          np.quantile(boot, 0.975),
            "pct_vs_planner":        (x[ok].mean() / ref[ok].mean() - 1) * 100,
            "share_faster_than_planner": float((d < 0).mean()) if a != "planner" else np.nan,
        })
    return pd.DataFrame(rows).sort_values("mean_ms").set_index("approach")


def analyse(runs: pd.DataFrame):
    pq = per_query(runs)
    summary = paired_vs_planner(pq)
    cell = [c for c in ["kind", "selectivity", "correlation"] if c in pq]
    by_cell = (pq.groupby(["approach"] + cell)["latency_ms"]
                 .agg(mean_ms="mean", median_ms="median").reset_index())
    summary.round(4).to_csv(RESULTS / "timing_summary.csv")
    by_cell.round(4).to_csv(RESULTS / "timing_by_cell.csv", index=False)

    reps = runs["rep"].nunique()
    print(f"\n  Warm-cache latency, median of {reps} interleaved runs per query "
          f"({summary['queries'].max()} queries). Paired vs stock PostgreSQL:")
    t = pd.DataFrame({
        "mean ms":   summary["mean_ms"].map("{:.3f}".format),
        "median ms": summary["median_ms"].map("{:.3f}".format),
        "p95 ms":    summary["p95_ms"].map("{:.2f}".format),
        "Δ vs planner, ms (95% CI)": [f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, lo, hi in
                                  zip(summary["mean_diff_vs_planner_ms"], summary["ci95_low_ms"],
                                      summary["ci95_high_ms"])],
        "faster on": summary["share_faster_than_planner"].map(
            lambda v: "—" if pd.isna(v) else f"{v:.0%}"),
    }, index=summary.index)
    try:
        from tabulate import tabulate
        print(tabulate(t, headers="keys", tablefmt="github", disable_numparse=True))
    except ImportError:
        print(t.to_string())
    print("\n  Δ = approach − planner, per query; CI excludes 0 ⇒ the difference is real.")
    print(f"  ✓ Saved: results/timing_summary.csv, results/timing_by_cell.csv\n")


def main():
    p = argparse.ArgumentParser(description="FVS Engine Phase 4 — fair latency timing harness")
    p.add_argument("--queries", type=int, default=450)
    p.add_argument("--reps", type=int, default=5, help="Timed repetitions per query (after 1 warm-up)")
    p.add_argument("--k", type=int, default=config.DEFAULT_K)
    p.add_argument("--batch", type=int, default=config.FETCH_BATCH_SIZE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget-model", type=str, default=None)
    p.add_argument("--analyse-only", action="store_true",
                   help="Re-analyse results/timing_runs.csv without re-timing")
    a = p.parse_args()
    if a.analyse_only:
        runs = pd.read_csv(RESULTS / "timing_runs.csv")
    else:
        runs = run_harness(a.queries, a.reps, a.k, a.batch, a.seed, a.budget_model)
    analyse(runs)


if __name__ == "__main__":
    main()
