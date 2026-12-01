"""
Phase 3 — Bailout & Hot-Swap Engine (The Route)
================================================
Integrates the ML budget estimator (Pranay's GBDT output) with the
PL/pgSQL fvs_search() function for live dynamic routing.

Architecture
────────────
                 ┌─────────────────────┐
   query_vec ───►│  Budget Estimator   │── io_budget (pages)
                 │  (GBDT / fallback)  │
                 └─────────────────────┘
                           │
                           ▼
                 ┌─────────────────────┐
   query_vec ───►│   fvs_search()      │◄── backend page counters
                 │   PL/pgSQL cursor   │
                 │   mid-flight bailout│
                 └─────────────────────┘
                           │
                    rows + telemetry
                           │
                           ▼
                 fvs_query_log (audit trail)

Usage
─────
  python phase3_bailout/fvs_engine.py --queries 50 --k 10
  python phase3_bailout/fvs_engine.py --budget-model path/to/gbdt_budget.pkl
  python phase3_bailout/fvs_engine.py --budget-source fixed --budget 3000
  python phase3_bailout/fvs_engine.py --budget-source planner-estimate   # no-ML baseline
  python phase3_bailout/fvs_engine.py --budget-source oracle-budget   # upper bound
  python phase3_bailout/fvs_engine.py --budget-source oracle-route    # upper bound
  Add --no-scan-guard for the between-batch-only ablation.
  Output: results/phase3_<variant>.csv
"""

import argparse
import csv
import os
import sys
import time
import pickle
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from phase3_bailout.budget_bridge import GBDTBudgetBridge
from utils.workload import (apply_hnsw_settings, exact_topk, load_workload,
                            summarize_reroute, workload_available)

try:
    import psycopg2
    import psycopg2.extras
    import numpy as np
except ImportError:
    sys.exit("❌  pip install psycopg2-binary numpy")

# Optional: tabulate + colorama for pretty output
try:
    from tabulate import tabulate
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    HAS_PRETTY = True
except ImportError:
    HAS_PRETTY = False


# ─────────────────────────────────────────────────────────────────────────────
#  BUDGET ESTIMATOR INTERFACE
#  Pranay's GBDT model predicts the max safe I/O budget (pages) for a query.
#  If his model is not available, we fall back to the config default.
# ─────────────────────────────────────────────────────────────────────────────

class BudgetEstimator(GBDTBudgetBridge):
    """
    Phase 3's budget estimator = phase3_bailout/budget_bridge.GBDTBudgetBridge,
    so there is ONE feature definition (the bridge's) shared with Pranay.
    (Previously this class built its own 7-feature vector while the bridge
    built 9, so a model trained on the bridge's features would have failed
    on every query and silently fallen back to the default budget.)
    """

    def __init__(self, model_path: Optional[str] = None):
        super().__init__(model_path)
        if self.model is None:
            if model_path:
                print(f"  ⚠  Could not load budget model {model_path}. "
                      f"Using default budget: {config.DEFAULT_IO_BUDGET_PAGES} pages")
            else:
                print(f"  → No GBDT model provided. Using default budget: "
                      f"{config.DEFAULT_IO_BUDGET_PAGES} pages")


class FixedBudgetEstimator:
    """Same budget for every query (the no-ML baseline)."""

    def __init__(self, pages: int):
        self.pages = int(pages)

    def predict_budget(self, query_vec, context=None) -> int:
        return self.pages


class PlannerEstimateBudgetEstimator:
    """
    No-ML baseline: budget = PostgreSQL's OWN cost estimate for the fallback
    plan (index scans off, so seqscan or GIN pre-filter), via EXPLAIN.

    PostgreSQL's cost unit is defined as one sequential page fetch
    (seq_page_cost = 1.0), so the estimate is used as a page count directly,
    with no calibration. EXPLAIN plans the query but reads no table pages.

    This is the ski-rental budget computed from the planner's statistics
    instead of a learned model. It is exactly as good as the planner's
    selectivity estimate: on the two-tag (conjunction) filters the planner
    overestimates matches ~9x, so this budget comes out too high. That gap is
    what a sampling-based probe (Pranay's model) should close.
    """

    def __init__(self):
        self.last_cost = None

    def predict_budget(self, query_vec, context=None) -> int:
        from phase3_bailout.budget_bridge import clamp_budget
        from utils.workload import filter_clause
        conn = context["conn"]
        with conn.cursor() as cur:
            cur.execute("SET LOCAL enable_indexscan = OFF")
            cur.execute("SET LOCAL enable_seqscan = ON")
            cur.execute("SET LOCAL enable_bitmapscan = ON")
            cur.execute(f"""
                EXPLAIN (FORMAT JSON)
                SELECT {config.ID_COLUMN} FROM {config.TABLE_NAME}
                {filter_clause(context.get("filter_tags"))}
                ORDER BY {config.VECTOR_COLUMN} <=> %s::vector LIMIT %s
            """, (vec_to_pg_literal(query_vec), context.get("k", config.DEFAULT_K)))
            self.last_cost = float(cur.fetchone()[0][0]["Plan"]["Total Cost"])
        conn.rollback()
        return clamp_budget(self.last_cost)


class OracleBudgetEstimator:
    """
    UPPER BOUNDS, not predictors: they read the measured Phase 1 costs of the
    very query being run. They show how good the engine would be with a
    perfect budget model / perfect probe, and so what Pranay's model is
    worth. Never report them as a learned result.

      kind="budget"  budget = true cost of the cheapest exact fallback
                     (min force_seqscan / force_prefilter pages). The
                     ski-rental budget: total <= 2x the better plan.
      kind="route"   perfect routing: skip HNSW (budget 0) when the fallback
                     is cheaper than the index, else an unlimited budget.
    """

    def __init__(self, kind: str, oracle_csv: str = config.ORACLE_RESULTS_CSV):
        import pandas as pd
        path = Path(__file__).resolve().parent.parent / oracle_csv
        df = pd.read_csv(path)
        piv = df.pivot_table(index="tag", columns="mode", values="pages_read", aggfunc="mean")
        self.fallback = piv[["force_seqscan", "force_prefilter"]].min(axis=1).to_dict()
        self.index = piv["force_index"].to_dict()
        self.kind = kind

    def predict_budget(self, query_vec, context=None) -> int:
        from phase3_bailout.budget_bridge import clamp_budget
        tag = (context or {}).get("tag")          # workload entry id
        if tag not in self.fallback:
            raise KeyError(f"tag {tag} not in the Phase 1 oracle CSV; rerun oracle_baseline.py")
        if self.kind == "budget":
            return clamp_budget(self.fallback[tag])
        if self.kind == "route":
            return 0 if self.fallback[tag] < self.index[tag] else config.BUDGET_MAX_PAGES
        raise ValueError(self.kind)


# ─────────────────────────────────────────────────────────────────────────────
#  DB HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_connection():
    conn = psycopg2.connect(**config.DB_CONFIG)
    conn.autocommit = False
    return conn


def load_query_vectors(n: int) -> list[np.ndarray]:
    npy_path = Path(__file__).parent.parent / "data" / "query_vectors.npy"
    if npy_path.exists():
        arr = np.load(npy_path)
        if len(arr) >= n:
            idx = np.random.choice(len(arr), n, replace=False)
            return [arr[i] for i in idx]
        return list(arr) + [
            arr[np.random.randint(len(arr))] + np.random.randn(arr.shape[1]) * 0.01
            for _ in range(n - len(arr))
        ]
    vecs = []
    for _ in range(n):
        v = np.random.randn(config.VECTOR_DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        vecs.append(v)
    return vecs


def vec_to_pg_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def check_cursor_uses_hnsw(conn, query_vec: np.ndarray, filter_tags=None) -> bool:
    """
    EXPLAIN the fvs_search() cursor query (via fvs_cursor_plan) and confirm
    it walks the HNSW index. If it doesn't, every 'hnsw' row is really from a
    seqscan + sort and the bailout results are meaningless.
    """
    with conn.cursor() as cur:
        apply_hnsw_settings(cur)
        cur.execute("SELECT * FROM fvs_cursor_plan(%s::vector, %s)",
                    (vec_to_pg_literal(query_vec), filter_tags))
        plan = "\n".join(r[0] for r in cur.fetchall())
    conn.rollback()
    ok = f"Index Scan using {config.INDEX_NAME}" in plan
    if ok:
        print(f"  ✓ Cursor plan uses {config.INDEX_NAME}")
    else:
        print(f"  ⚠  Cursor plan does NOT use {config.INDEX_NAME}:\n{plan}")
    return ok


# ─────────────────────────────────────────────────────────────────────────────
#  AUDIT LOG
# ─────────────────────────────────────────────────────────────────────────────

def log_to_db(conn, record: dict):
    """Write telemetry to fvs_query_log for paper reproducibility."""
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO fvs_query_log
                    (query_id, phase, mode, k, latency_ms, pages_read,
                     rows_fetched, bailed_out, bail_page, recall_at_k)
                VALUES
                    (%(query_id)s, %(phase)s, %(mode)s, %(k)s,
                     %(latency_ms)s, %(pages_read)s, %(rows_fetched)s,
                     %(bailed_out)s, %(bail_page)s, %(recall_at_k)s)
            """, record)
        conn.commit()
    except Exception:
        conn.rollback()  # Non-fatal; don't crash benchmark on log failure


# ─────────────────────────────────────────────────────────────────────────────
#  CORE FVS SEARCH DRIVER
# ─────────────────────────────────────────────────────────────────────────────

def run_fvs_query(
    conn,
    query_vec: np.ndarray,
    k: int,
    budget_pages: int,
    batch_size: int,
    query_id: int,
    filter_tags=None,
    scan_guard: bool = True,
) -> dict:
    """
    Execute one FVS engine query and return structured telemetry.
    
    Calls fvs_search(query_vec, k, budget_pages, batch_size) in PostgreSQL
    and collects the full result set + metadata.
    """
    vec_lit = vec_to_pg_literal(query_vec)

    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        apply_hnsw_settings(cur)
        t0 = time.perf_counter()
        cur.execute("""
            SELECT
                rank, id, image_id, question, answer, category,
                distance, source, pages_at_fetch, reroute
            FROM fvs_search(
                %s::vector,
                %s,   -- k
                %s,   -- io_budget
                %s,   -- batch_size
                %s,   -- filter tags, row must contain all (NULL = unfiltered)
                %s    -- in-scan budget guard
            )
        """, (vec_lit, k, budget_pages, batch_size, filter_tags, scan_guard))
        rows = cur.fetchall()
        latency_ms = (time.perf_counter() - t0) * 1000
        conn.rollback()

    # Parse telemetry from results
    outcome      = summarize_reroute(rows)
    hnsw_rows    = [r for r in rows if r["source"] == "hnsw"]
    max_pages    = max((r["pages_at_fetch"] for r in rows), default=0)
    last_hnsw    = max((r["pages_at_fetch"] for r in hnsw_rows), default=0)
    reason       = outcome["reroute_reason"]
    bailed_out   = outcome["bailed_out"]
    # Pages read by the HNSW phase as of its last emitted row (a lower bound on
    # the bail point; an in-scan bailout may fire before any HNSW row, giving 0).
    bail_page    = last_hnsw if bailed_out else None

    return {
        "query_id":         query_id,
        "k":                k,
        "budget_pages":     budget_pages,
        "batch_size":       batch_size,
        "latency_ms":       round(latency_ms, 3),
        "hnsw_rows":        len(hnsw_rows),
        "seqscan_rows":     outcome["fallback_rows"],
        "fallback_plan":    outcome["fallback_plan"],
        "bailed_out":       bailed_out,
        "reroute_reason":   reason,
        "bail_page":        bail_page,
        "max_pages_read":   max_pages,
        "total_rows":       len(rows),
        "result_ids":       [r["id"] for r in rows],
    }


# ─────────────────────────────────────────────────────────────────────────────
#  RECALL COMPUTATION (against planner-free ground truth)
# ─────────────────────────────────────────────────────────────────────────────

def get_ground_truth(conn, vec_lit: str, k: int, filter_tags=None) -> set[int]:
    """Exact (filtered) top-K via forced seqscan — HNSW is approximate."""
    with conn.cursor() as cur:
        ids = exact_topk(cur, vec_lit, k, filter_tags)
    conn.rollback()
    return ids


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN BENCHMARK LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_fvs_engine(
    num_queries: int,
    k: int,
    batch_size: int,
    budget_estimator: BudgetEstimator,
    compute_recall: bool = True,
    scan_guard: bool = True,
    variant: str = "fvs_engine",
):
    print(f"\n{'='*60}")
    print(f"  FVS ENGINE — Phase 3: Live Bailout + Hot-Swap  [{variant}]")
    print(f"  Queries: {num_queries}  |  K: {k}  |  Batch: {batch_size}  |  In-scan guard: {scan_guard}")
    print(f"{'='*60}\n")

    conn = get_connection()
    if workload_available(conn):
        entries = load_workload(conn, limit=num_queries)
        print(f"  → Running {len(entries)} filtered workload entries")
    else:
        print("  ⚠  No filtered workload — running UNFILTERED queries "
              "(run phase1_oracle/generate_workload.py).")
        entries = [{"tag": None, "query_id": i, "vec": v, "selectivity": None,
                    "correlation": None} for i, v in enumerate(load_query_vectors(num_queries))]
    if entries and not check_cursor_uses_hnsw(conn, entries[0]["vec"], entries[0].get("filter_tags")):
        print("  ⚠  Continuing, but 'hnsw' rows are NOT index results.\n")

    out_path = Path(__file__).parent.parent / "results" / f"phase3_{variant}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "query_id", "budget_pages", "latency_ms", "max_pages_read",
        "hnsw_rows", "seqscan_rows", "bailed_out", "bail_page",
        "recall_at_k", "total_rows",
        "reroute_reason", "fallback_plan", "scan_guard",
        "tag", "kind", "selectivity", "correlation", "variant",
    ]

    all_results = []

    with open(out_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for entry in entries:
            vec, tag, ftags = entry["vec"], entry["tag"], entry.get("filter_tags")
            q_idx = tag if tag is not None else entry["query_id"]

            # ── 1. Get ML budget prediction ───────────────────────────────
            context = {"tag": tag, "filter_tags": ftags, "k": k, "conn": conn}
            budget = budget_estimator.predict_budget(vec, context)
            conn.rollback()   # discard anything the probe did in this txn

            # ── 2. Run FVS search ─────────────────────────────────────────
            try:
                result = run_fvs_query(conn, vec, k, budget, batch_size, q_idx, ftags, scan_guard)
            except Exception as e:
                print(f"  ⚠  Query {q_idx}: {e}")
                conn.rollback()
                continue

            # ── 3. Optional recall computation ────────────────────────────
            recall = 0.0
            if compute_recall:
                try:
                    vec_lit = vec_to_pg_literal(vec)
                    gt = get_ground_truth(conn, vec_lit, k, ftags)
                    retrieved = set(result["result_ids"])
                    recall = len(retrieved & gt) / max(len(gt), 1)
                except Exception:
                    recall = -1.0  # Sentinel: recall computation failed

            # ── 4. Log to DB and CSV ──────────────────────────────────────
            log_record = {
                "query_id":    q_idx,
                "phase":       "fvs_engine",
                "mode":        "fvs",
                "k":           k,
                "latency_ms":  result["latency_ms"],
                "pages_read":  result["max_pages_read"],
                "rows_fetched": result["total_rows"],
                "bailed_out":  result["bailed_out"],
                "bail_page":   result["bail_page"],
                "recall_at_k": round(recall, 4),
            }
            log_to_db(conn, log_record)

            csv_record = {
                "query_id":      q_idx,
                "budget_pages":  budget,
                "latency_ms":    result["latency_ms"],
                "max_pages_read": result["max_pages_read"],
                "hnsw_rows":     result["hnsw_rows"],
                "seqscan_rows":  result["seqscan_rows"],
                "bailed_out":    result["bailed_out"],
                "bail_page":     result["bail_page"],
                "recall_at_k":   round(recall, 4),
                "total_rows":    result["total_rows"],
                "reroute_reason": result["reroute_reason"],
                "fallback_plan": result["fallback_plan"],
                "scan_guard":    scan_guard,
                "tag":           tag,
                "kind":          entry.get("kind"),
                "selectivity":   entry["selectivity"],
                "correlation":   entry["correlation"],
                "variant":       variant,
            }
            writer.writerow(csv_record)
            all_results.append(csv_record)

            # ── 5. Console output ─────────────────────────────────────────
            if HAS_PRETTY:
                bail_flag = (
                    f"{Fore.RED}✗ BAIL{Style.RESET_ALL}" if result["bailed_out"]
                    else f"{Fore.GREEN}✓ OK  {Style.RESET_ALL}"
                )
            else:
                bail_flag = "BAIL" if result["bailed_out"] else "OK  "

            print(
                f"  [{q_idx:03d}] {bail_flag} | "
                f"budget={budget:6d}pg | "
                f"used={result['max_pages_read']:4d}pg | "
                f"lat={result['latency_ms']:7.1f}ms | "
                f"recall={recall:.3f} | "
                f"hnsw={result['hnsw_rows']} fallback={result['seqscan_rows']}"
            )

    conn.close()

    # ── Summary ───────────────────────────────────────────────────────────────
    if all_results:
        n = len(all_results)
        bailouts = sum(1 for r in all_results if r["bailed_out"])
        avg_lat  = sum(r["latency_ms"]    for r in all_results) / n
        avg_pg   = sum(r["max_pages_read"] for r in all_results) / n
        avg_rec  = sum(r["recall_at_k"]   for r in all_results) / n

        print(f"\n  ── Phase 3 Summary ─────────────────────────────────────────")
        print(f"  Queries         : {n}")
        print(f"  Bailouts        : {bailouts} / {n} ({bailouts/n*100:.1f}%)")
        print(f"  Avg latency     : {avg_lat:.1f} ms")
        print(f"  Avg pages read  : {avg_pg:.1f}")
        print(f"  Avg recall@{k}   : {avg_rec:.4f}")
        print(f"\n  ✓ Results saved to: {out_path}\n")

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FVS Engine Phase 3 — Live Bailout & Hot-Swap"
    )
    parser.add_argument("--queries",      type=int,  default=50)
    parser.add_argument("--k",            type=int,  default=config.DEFAULT_K)
    parser.add_argument("--batch",        type=int,  default=config.FETCH_BATCH_SIZE)
    parser.add_argument("--budget-model", type=str,  default=None,
                        help="Path to Pranay's GBDT .pkl model (optional)")
    parser.add_argument("--no-recall",    action="store_true",
                        help="Skip recall computation (faster runs)")
    parser.add_argument("--no-scan-guard", action="store_true",
                        help="Disable the in-scan budget guard (between-batch checks only)")
    parser.add_argument("--budget-source", default="model",
                        choices=["model", "fixed", "planner-estimate", "oracle-budget", "oracle-route"],
                        help="model: --budget-model (or the config default); fixed: --budget "
                             "for every query; planner-estimate: PostgreSQL's own cost estimate "
                             "of the fallback (no ML); oracle-*: upper bounds from the Phase 1 CSV")
    parser.add_argument("--budget",       type=int,  default=config.DEFAULT_IO_BUDGET_PAGES,
                        help="Pages per query for --budget-source fixed")
    parser.add_argument("--variant",      type=str,  default=None,
                        help="Run name; output goes to results/phase3_<variant>.csv "
                             "(default: derived from the budget source and guard)")
    args = parser.parse_args()

    if args.budget_source == "model":
        estimator = BudgetEstimator(model_path=args.budget_model)
        default_variant = "model" if args.budget_model else "default_budget"
    elif args.budget_source == "fixed":
        estimator = FixedBudgetEstimator(args.budget)
        default_variant = f"fixed{args.budget}"
    elif args.budget_source == "planner-estimate":
        estimator = PlannerEstimateBudgetEstimator()
        default_variant = "planner_estimate"
    else:
        kind = args.budget_source.split("-", 1)[1]
        estimator = OracleBudgetEstimator(kind)
        default_variant = f"oracle_{kind}"
    variant = args.variant or (default_variant + ("_noguard" if args.no_scan_guard else ""))

    run_fvs_engine(
        num_queries=args.queries,
        k=args.k,
        batch_size=args.batch,
        budget_estimator=estimator,
        compute_recall=not args.no_recall,
        scan_guard=not args.no_scan_guard,
        variant=variant,
    )


if __name__ == "__main__":
    main()
