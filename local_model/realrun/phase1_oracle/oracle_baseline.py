"""
Phase 1 — The Python Oracle (Baseline & Planner Regret)
========================================================
Establishes the ground-truth cost of allowing (or forcing) PostgreSQL to
use its default planner on PathVQA vector queries.

What this script does
─────────────────────
1. Connects to PostgreSQL via psycopg2.
2. For each of N test queries it runs three trials:
     • normal     — planner free choice (default)
     • force_index — SET enable_seqscan = OFF  (index-only path)
     • force_seqscan — SET enable_seqscan = ON, enable_indexscan = OFF (full scan)
3. For every trial it collects:
     • wall-clock latency (ms)
     • 8KB buffer-page reads from pg_buffercache
     • EXPLAIN ANALYZE plan type (index scan vs seq scan)
     • recall@K vs the ground-truth result set
4. Writes raw results to results/phase1_oracle_baseline.csv.
5. Prints a summary table (Planner Regret = latency_force_index - latency_seqscan).

Usage
─────
  python phase1_oracle/oracle_baseline.py [--queries 200] [--k 10]

Dependencies
────────────
  pip install psycopg2-binary pandas numpy tqdm tabulate colorama
"""

import argparse
import csv
import io
import os
import sys
import time
import random
from pathlib import Path
from typing import Optional

# Add parent dir to path so we can import config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from utils.workload import (apply_hnsw_settings, filter_clause,
                            load_workload, workload_available)

try:
    import psycopg2
    import psycopg2.extras
except ImportError:
    sys.exit("❌  psycopg2 not found. Run:  pip install psycopg2-binary")

try:
    import pandas as pd
    import numpy as np
    from tqdm import tqdm
    from tabulate import tabulate
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
except ImportError:
    sys.exit("❌  Missing deps. Run:  pip install pandas numpy tqdm tabulate colorama")


# ─────────────────────────────────────────────────────────────────────────────
#  DB HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_connection():
    """Return a new psycopg2 connection using settings from config.py."""
    return psycopg2.connect(**config.DB_CONFIG)


def set_planner_mode(cur, mode: str):
    """
    Inject session-level planner flags before a query.
    
    Parameters
    ----------
    mode : str
        'normal'        → reset everything to defaults
        'force_index'   → enable_seqscan = OFF  (force HNSW index)
        'force_seqscan' → enable_indexscan = OFF + enable_bitmapscan = OFF
    """
    if mode == "normal":
        cur.execute("SET enable_seqscan     = ON;")
        cur.execute("SET enable_indexscan   = ON;")
        cur.execute("SET enable_bitmapscan  = ON;")
    elif mode == "force_index":
        # Bitmap OFF too: with a filter, a GIN bitmap scan + sort would
        # otherwise sneak in instead of the HNSW index.
        cur.execute("SET enable_seqscan     = OFF;")
        cur.execute("SET enable_indexscan   = ON;")
        cur.execute("SET enable_bitmapscan  = OFF;")
    elif mode == "force_seqscan":
        cur.execute("SET enable_seqscan     = ON;")
        cur.execute("SET enable_indexscan   = OFF;")
        cur.execute("SET enable_bitmapscan  = OFF;")
    elif mode == "force_prefilter":
        # Filter first via the fvs_tags GIN index, then exact distance on
        # matching rows only (Lu et al. SIGMOD'26: best at low selectivity).
        cur.execute("SET enable_seqscan     = OFF;")
        cur.execute("SET enable_indexscan   = OFF;")
        cur.execute("SET enable_bitmapscan  = ON;")
    elif mode in PGVECTOR_MODES:
        # Stock PostgreSQL (planner's own choice) + one pgvector knob a DBA
        # could set globally instead of using the FVS engine. Must run AFTER
        # apply_hnsw_settings(), which resets the HNSW knobs to config.
        set_planner_mode(cur, "normal")
        guc, value = PGVECTOR_MODES[mode]
        cur.execute(f"SET {guc} = {value};")
    else:
        raise ValueError(f"Unknown planner mode: {mode!r}")


# pgvector's own controls, as baselines (mode -> (setting, value)).
#   pgv_capN     hnsw.max_scan_tuples = N: the iterative scan gives up after N
#                index tuples. Caps the thrash, but can return < K rows.
#   pgv_relaxed  hnsw.iterative_scan = relaxed_order: results may come back
#                slightly out of distance order, so the scan does less work.
PGVECTOR_MODES = {
    "pgv_cap1000": ("hnsw.max_scan_tuples", 1000),
    "pgv_cap2000": ("hnsw.max_scan_tuples", 2000),
    "pgv_cap5000": ("hnsw.max_scan_tuples", 5000),
    "pgv_relaxed": ("hnsw.iterative_scan", "relaxed_order"),
}


def planner_regret_vs_best(df) -> "pd.DataFrame | None":
    """
    Per query: what PostgreSQL's own choice (mode 'normal') cost in pages,
    minus the cheapest of the three plans it could have picked (forced HNSW
    index, forced seqscan, forced pre-filter). 0 = it chose the best plan.

    This is the regret of the planner's DECISION. The pitch's definition
    (forced index − forced seqscan) compares two forced plans, so it shows
    "regret" even where PostgreSQL never picks the index.
    Note: the index can miss results (recall < 1) while the other two are exact.
    """
    import pandas as pd
    plans = ["force_index", "force_seqscan", "force_prefilter"]
    if "tag" not in df or df["tag"].isna().all() or not set(plans + ["normal"]) <= set(df["mode"]):
        return None
    piv = df.pivot_table(index=["tag", "kind", "selectivity", "correlation"], columns="mode",
                         values="pages_read", aggfunc="mean")
    out = pd.DataFrame({
        "planner_pages": piv["normal"],
        "best_pages":    piv[plans].min(axis=1),
        "best_plan":     piv[plans].idxmin(axis=1),
    })
    out["regret_pages"] = (out["planner_pages"] - out["best_pages"]).clip(lower=0)
    return out.reset_index()


def get_pages_in_buffer(cur, table_name: str = config.TABLE_NAME) -> int:
    """
    Count how many 8KB pages of `table_name` are currently loaded in
    the shared buffer pool (via pg_buffercache).
    """
    cur.execute("""
        SELECT COUNT(*)
        FROM pg_buffercache bc
        JOIN pg_class pc ON bc.relfilenode = pc.relfilenode
        WHERE pc.relname = %s
    """, (table_name,))
    return int(cur.fetchone()[0])


def get_pages_read(cur, table_name: str = config.TABLE_NAME) -> int:
    """
    This backend's cumulative logical page reads (heap + indexes + TOAST) for
    `table_name`, via fvs_pages_read_by_backend() in sql/fvs_engine_function.sql.

    Take a before/after delta inside ONE transaction. Same unit as the FVS
    engine's I/O budget, so Phase 1 numbers are valid GBDT training targets.
    (get_pages_in_buffer() measures cache residency, which is ~0 on a warm
    cache regardless of how many pages the query touched.)
    """
    cur.execute("SELECT fvs_pages_read_by_backend(%s)", (table_name,))
    return int(cur.fetchone()[0])


def flush_buffer_cache(conn):
    """
    Flush shared buffers so each trial starts cold.
    Requires superuser. Uses pg_prewarm trick via pg_cancel_backend
    or simply calls SELECT pg_stat_reset() to reset counters.
    
    NOTE: A true cache flush needs:
        sudo -u postgres psql -c "SELECT pg_stat_reset();"
    or restart PostgreSQL. Here we do a best-effort stats reset.
    """
    with conn.cursor() as cur:
        try:
            cur.execute("SELECT pg_stat_reset();")
            conn.commit()
        except Exception:
            conn.rollback()


def get_query_plan(cur, sql: str, params) -> str:
    """Run EXPLAIN (no ANALYZE) and return the first plan node type."""
    cur.execute(f"EXPLAIN {sql}", params)
    rows = cur.fetchall()
    if rows:
        first_line = rows[0][0]
        if "Index Scan" in first_line or "Index Only Scan" in first_line:
            return "index_scan"
        elif "Seq Scan" in first_line:
            return "seq_scan"
        elif "Bitmap" in first_line:
            return "bitmap_scan"
    return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
#  VECTOR QUERY BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def load_query_vectors(n: int) -> list[np.ndarray]:
    """
    Load or generate query vectors.
    
    Priority:
    1. Load from data/query_vectors.npy if it exists (pre-extracted).
    2. Sample from existing pathvqa.embedding rows (requires DB connection).
    3. Fall back to synthetic random unit vectors for dry-run testing.
    """
    npy_path = Path(__file__).parent.parent / "data" / "query_vectors.npy"
    if npy_path.exists():
        arr = np.load(npy_path)
        # If we have more than requested, sample; if fewer, repeat with noise
        if len(arr) >= n:
            idx = np.random.choice(len(arr), n, replace=False)
            return [arr[i] for i in idx]
        else:
            # Pad by repeating with small Gaussian noise
            pad = n - len(arr)
            noise = arr[np.random.choice(len(arr), pad)] + np.random.randn(pad, arr.shape[1]) * 0.01
            return list(arr) + list(noise)

    # Try sampling from DB
    try:
        conn = get_connection()
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {config.VECTOR_COLUMN}::text
                FROM {config.TABLE_NAME}
                ORDER BY RANDOM()
                LIMIT %s
            """, (n,))
            rows = cur.fetchall()
        conn.close()
        if rows:
            vecs = [np.fromstring(r[0].strip('[]'), sep=',') for r in rows]
            print(f"  → Sampled {len(vecs)} query vectors from database.")
            return vecs
    except Exception as e:
        print(f"  ⚠  Could not sample from DB ({e}). Using synthetic vectors.")

    # Fallback: synthetic unit vectors
    print(f"  → Generating {n} synthetic unit vectors (dim={config.VECTOR_DIM}).")
    vecs = []
    for _ in range(n):
        v = np.random.randn(config.VECTOR_DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        vecs.append(v)
    return vecs


def vec_to_pg_literal(v: np.ndarray) -> str:
    """Convert numpy array to pgvector literal string '[0.1, 0.2, ...]'."""
    return '[' + ','.join(f'{x:.6f}' for x in v) + ']'


# ─────────────────────────────────────────────────────────────────────────────
#  RECALL COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def get_ground_truth(cur, vec_literal: str, k: int, tag=None) -> set[int]:
    """
    Compute the EXACT (filtered) top-K by forcing a sequential scan. Index
    paths must be disabled: HNSW is approximate, so letting the planner use it
    would make the 'ground truth' itself approximate and inflate recall.
    """
    set_planner_mode(cur, "force_seqscan")
    cur.execute(f"""
        SELECT {config.ID_COLUMN}
        FROM {config.TABLE_NAME}
        {filter_clause(tag)}
        ORDER BY {config.VECTOR_COLUMN} <=> %s::vector
        LIMIT %s
    """, (vec_literal, k))
    return {row[0] for row in cur.fetchall()}


def compute_recall(result_ids: list[int], ground_truth_ids: set[int]) -> float:
    """Recall@K = |retrieved ∩ ground_truth| / K."""
    if not ground_truth_ids:
        return 0.0
    return len(set(result_ids) & ground_truth_ids) / len(ground_truth_ids)


# ─────────────────────────────────────────────────────────────────────────────
#  SINGLE QUERY TRIAL
# ─────────────────────────────────────────────────────────────────────────────

def run_single_trial(
    cur,
    vec_literal: str,
    k: int,
    mode: str,
    ground_truth: set[int],
    tag: Optional[int] = None,
) -> dict:
    """
    Run one query (optionally filtered by workload tag) in one planner mode.
    Returns a dict of telemetry metrics.
    """
    # HNSW runtime settings from config first, then the mode (which may
    # override an HNSW knob for the pgv_* baselines)
    apply_hnsw_settings(cur, local=False)
    set_planner_mode(cur, mode)

    # Snapshot this backend's page-read counters BEFORE
    pages_before = get_pages_read(cur)
    cur.execute("SELECT fvs_pages_read_by_backend(%s, TRUE)", (config.TABLE_NAME,))
    phys_before = int(cur.fetchone()[0])

    # ── Run the vector similarity query ──────────────────────────────────────
    sql = f"""
        SELECT {config.ID_COLUMN}
        FROM {config.TABLE_NAME}
        {filter_clause(tag)}
        ORDER BY {config.VECTOR_COLUMN} <=> %s::vector
        LIMIT %s
    """
    t0 = time.perf_counter()
    cur.execute(sql, (vec_literal, k))
    rows = cur.fetchall()
    latency_ms = (time.perf_counter() - t0) * 1_000

    # Snapshot page-read counter AFTER
    pages_after = get_pages_read(cur)
    pages_read  = max(pages_after - pages_before, 0)
    cur.execute("SELECT fvs_pages_read_by_backend(%s, TRUE)", (config.TABLE_NAME,))
    pages_physical = max(int(cur.fetchone()[0]) - phys_before, 0)

    result_ids = [r[0] for r in rows]
    recall = compute_recall(result_ids, ground_truth)

    # Get plan type (lightweight EXPLAIN, no overhead for ANALYZE)
    plan_type = get_query_plan(cur, sql, (vec_literal, k))

    return {
        "mode":        mode,
        "latency_ms":  round(latency_ms, 3),
        "pages_read":  pages_read,
        "pages_physical": pages_physical,
        "rows_fetched": len(result_ids),
        "recall_at_k": round(recall, 4),
        "plan_type":   plan_type,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  NEGATIVE-CORRELATION INJECTION
# ─────────────────────────────────────────────────────────────────────────────

def inject_negative_correlation(conn, fraction: float = 0.3):
    """
    For `fraction` of rows, overwrite the `anti_label` column with a
    category value that is negatively correlated to the actual embedding
    cluster. This simulates the 'Label Interference' scenario described in
    the pitch deck.
    
    Safe to call multiple times — uses an UPDATE with WHERE clause.
    """
    with conn.cursor() as cur:
        cur.execute(f"""
            UPDATE {config.TABLE_NAME}
            SET anti_label = 'interference_' || (RANDOM() * 100)::INT::TEXT
            WHERE id IN (
                SELECT id FROM {config.TABLE_NAME}
                ORDER BY RANDOM()
                LIMIT (SELECT COUNT(*) * %s FROM {config.TABLE_NAME})::INT
            )
        """, (fraction,))
    conn.commit()
    print(f"  → Injected negative-correlation labels into {fraction*100:.0f}% of rows.")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN ORACLE LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_oracle_baseline(num_queries: int, k: int, output_csv: str, inject_nc: bool,
                        use_workload: bool = True):
    """
    Main loop: run num_queries across all planner modes, collect telemetry,
    write CSV, print summary.

    With a generated filtered workload (generate_workload.py) and
    use_workload=True, each "query" is one workload entry (vector + filter
    tag) and query_id in the CSV is the workload tag. Otherwise falls back to
    unfiltered queries, which cannot show label interference.
    """
    print(f"\n{'='*60}")
    print(f"  FVS ENGINE — Phase 1: Oracle Baseline")
    print(f"  Queries: {num_queries}  |  K: {k}  |  Modes: {config.ORACLE_FORCE_MODES}")
    print(f"{'='*60}\n")

    # ── Connect ───────────────────────────────────────────────────────────────
    try:
        conn = get_connection()
        conn.autocommit = False
        print(f"  ✓ Connected to PostgreSQL @ {config.DB_CONFIG['host']}:{config.DB_CONFIG['port']}/{config.DB_CONFIG['dbname']}")
    except Exception as e:
        sys.exit(f"  ❌  DB connection failed: {e}\n  → Check config.py / .env settings.")

    # ── Optional: inject negative correlation ─────────────────────────────────
    if inject_nc:
        inject_negative_correlation(conn)

    # ── Load queries: filtered workload, or plain vectors ─────────────────────
    if use_workload and workload_available(conn):
        entries = load_workload(conn, limit=num_queries)
        print(f"\n  Loaded {len(entries)} filtered workload entries "
              f"(stratified across selectivity × correlation).")
    else:
        if use_workload:
            print(f"\n  {Fore.YELLOW}⚠  No filtered workload found — running UNFILTERED queries."
                  f" Run phase1_oracle/generate_workload.py to test label interference.{Style.RESET_ALL}")
        print(f"\n  Loading {num_queries} query vectors...")
        entries = [{"tag": None, "query_id": i, "vec": v, "selectivity": None,
                    "correlation": None, "n_matching": None, "kind": None,
                    "filter_tags": None}
                   for i, v in enumerate(load_query_vectors(num_queries))]

    # ── Ensure output dir exists ──────────────────────────────────────────────
    out_path = Path(__file__).parent.parent / output_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Run trials ────────────────────────────────────────────────────────────
    all_results = []
    fieldnames = [
        "query_id", "mode", "latency_ms", "pages_read", "pages_physical",
        "rows_fetched", "recall_at_k", "plan_type",
        "tag", "base_query_id", "selectivity", "correlation", "n_matching", "kind",
    ]

    with open(out_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        with conn.cursor() as cur:
            for entry in tqdm(entries, desc="  Running Oracle", unit="query", ncols=70):
                tag = entry["tag"]
                q_idx = tag if tag is not None else entry["query_id"]
                vec_lit = vec_to_pg_literal(entry["vec"])
                meta = {
                    "tag": tag, "base_query_id": entry["query_id"],
                    "selectivity": entry["selectivity"],
                    "correlation": entry["correlation"],
                    "n_matching": entry["n_matching"],
                    "kind": entry["kind"],
                }
                ftags = entry["filter_tags"]

                # Ground truth (planner-free reference)
                try:
                    ground_truth = get_ground_truth(cur, vec_lit, k, ftags)
                    conn.rollback()  # Reset session state between ground-truth and trials
                except Exception as e:
                    tqdm.write(f"  ⚠  Query {q_idx}: ground-truth failed ({e}). Skipping.")
                    conn.rollback()
                    continue

                for mode in config.ORACLE_FORCE_MODES:
                    try:
                        result = run_single_trial(cur, vec_lit, k, mode, ground_truth, ftags)
                        result["query_id"] = q_idx
                        result.update(meta)
                        writer.writerow(result)
                        all_results.append(result)
                        conn.rollback()  # Isolate session flags between modes
                    except Exception as e:
                        tqdm.write(f"  ⚠  Query {q_idx} / {mode}: {e}")
                        conn.rollback()

    conn.close()

    # ── Summary ───────────────────────────────────────────────────────────────
    if not all_results:
        print("\n  ❌  No results collected. Is the database populated?")
        return

    df = pd.DataFrame(all_results)
    summary = df.groupby("mode").agg(
        avg_latency_ms=("latency_ms",  "mean"),
        p95_latency_ms=("latency_ms",  lambda x: x.quantile(0.95)),
        avg_pages_read=("pages_read",  "mean"),
        avg_recall=    ("recall_at_k", "mean"),
        n_queries=     ("query_id",    "count"),
    ).round(3)

    print(f"\n{Fore.CYAN}  ── Oracle Baseline Summary ──────────────────────────────{Style.RESET_ALL}")
    print(tabulate(summary, headers="keys", tablefmt="github"))

    # ── Planner Regret ────────────────────────────────────────────────────────
    if "force_index" in summary.index and "force_seqscan" in summary.index:
        regret_ms = summary.loc["force_index", "avg_latency_ms"] - \
                    summary.loc["force_seqscan", "avg_latency_ms"]
        regret_pages = summary.loc["force_index", "avg_pages_read"] - \
                       summary.loc["force_seqscan", "avg_pages_read"]
        print(f"\n  {Fore.YELLOW}★ PLANNER REGRET{Style.RESET_ALL}")
        print(f"    Latency delta (index vs seqscan) : {regret_ms:+.1f} ms")
        print(f"    Page-read delta                  : {regret_pages:+.1f} pages")
        print(f"    → Positive regret = HNSW index is WORSE than seqscan on this data.")

    # ── Planner Regret per workload cell (where label interference shows) ────
    if df["selectivity"].notna().any() and {"force_index", "force_seqscan"} <= set(df["mode"]):
        cell = df.pivot_table(index=["kind", "selectivity", "correlation"], columns="mode",
                              values=["latency_ms", "pages_read"], aggfunc="mean")
        out = pd.DataFrame({
            "regret_ms":    cell[("latency_ms", "force_index")] - cell[("latency_ms", "force_seqscan")],
            "regret_pages": cell[("pages_read", "force_index")] - cell[("pages_read", "force_seqscan")],
            "planner_pages": cell[("pages_read", "normal")] if ("pages_read", "normal") in cell.columns else np.nan,
            "index_pages":  cell[("pages_read", "force_index")],
            "seqscan_pages": cell[("pages_read", "force_seqscan")],
        })
        if ("pages_read", "force_prefilter") in cell.columns:
            out["prefilter_pages"] = cell[("pages_read", "force_prefilter")]
        print(f"\n  {Fore.YELLOW}★ PLANNER REGRET (pitch definition: forced index − forced seqscan)"
              f"{Style.RESET_ALL}")
        print(tabulate(out.round(1), headers="keys", tablefmt="github"))

    # ── Planner Regret vs the best plan (PostgreSQL's actual choice) ─────────
    reg = planner_regret_vs_best(df)
    if reg is not None:
        cell = reg.groupby(["kind", "selectivity", "correlation"]).agg(
            planner_pages=("planner_pages", "mean"),
            best_pages=("best_pages", "mean"),
            regret_pages=("regret_pages", "mean"),
            queries_with_regret=("regret_pages", lambda r: f"{(r > 0.05 * reg.loc[r.index, 'best_pages']).mean():.0%}"),
        )
        print(f"\n  {Fore.YELLOW}★ PLANNER REGRET vs BEST PLAN "
              f"(PostgreSQL's choice − cheapest of index / seqscan / pre-filter, pages){Style.RESET_ALL}")
        print(tabulate(cell.round(1), headers="keys", tablefmt="github"))
        print(f"    Total over all queries: {reg['regret_pages'].sum():,.0f} pages "
              f"({reg['regret_pages'].sum() / reg['planner_pages'].sum():.0%} of what PostgreSQL read)")

    print(f"\n  ✓ Raw results saved to: {out_path}\n")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FVS Engine Phase 1 — Oracle Baseline & Planner Regret"
    )
    parser.add_argument("--queries",   type=int,  default=config.ORACLE_NUM_QUERIES,
                        help="Number of test queries to run (default: %(default)s)")
    parser.add_argument("--k",         type=int,  default=config.DEFAULT_K,
                        help="Top-K results per query (default: %(default)s)")
    parser.add_argument("--output",    type=str,  default=config.ORACLE_RESULTS_CSV,
                        help="Output CSV path (default: %(default)s)")
    parser.add_argument("--inject-nc", action="store_true",
                        help="(Legacy) randomise the anti_label column. No query filters on it; "
                             "use generate_workload.py for real label interference.")
    parser.add_argument("--no-workload", action="store_true",
                        help="Ignore the filtered workload and run unfiltered queries")
    args = parser.parse_args()

    df = run_oracle_baseline(
        num_queries=args.queries,
        k=args.k,
        output_csv=args.output,
        inject_nc=args.inject_nc,
        use_workload=not args.no_workload,
    )


if __name__ == "__main__":
    main()

