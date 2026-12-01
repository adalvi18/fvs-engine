"""
Phase 2 — PL/pgSQL Cursor Loop (The Sandbox)
=============================================
This module is the Python-side driver for the Phase 2 sandbox test:
it exercises the PL/pgSQL cursor loop with a *hardcoded* I/O budget
(no ML integration yet) to verify that:

  1. The cursor opens correctly against the HNSW index.
  2. FETCH micro-batching works (config.FETCH_BATCH_SIZE rows per checkpoint).
  3. The backend page counter returns live page counts.
  4. The hardcoded budget fires and closes the cursor at the right moment.

Runs the filtered workload (generate_workload.py) when present.

The actual cursor logic lives in sql/fvs_engine_function.sql.
This script calls fvs_search() and captures the per-row telemetry.

Usage
─────
  python phase2_plpgsql/cursor_sandbox.py [--queries 20] [--budget 500]
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from utils.workload import (apply_hnsw_settings, load_workload, summarize_reroute,
                            workload_available)

try:
    import psycopg2
    import psycopg2.extras
    import numpy as np
    from tabulate import tabulate
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
except ImportError:
    sys.exit("❌  pip install psycopg2-binary numpy tabulate colorama")


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_connection():
    conn = psycopg2.connect(**config.DB_CONFIG)
    conn.autocommit = False
    return conn


def load_query_vectors(n: int) -> list[np.ndarray]:
    npy_path = Path(__file__).parent.parent / "data" / "query_vectors.npy"
    if npy_path.exists():
        arr = np.load(npy_path)
        idx = np.random.choice(len(arr), min(n, len(arr)), replace=False)
        return [arr[i] for i in idx]
    # Fallback: synthetic
    vecs = []
    for _ in range(n):
        v = np.random.randn(config.VECTOR_DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        vecs.append(v)
    return vecs


def vec_to_pg_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


# ─────────────────────────────────────────────────────────────────────────────
#  PHASE 2 SANDBOX RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_cursor_sandbox(num_queries: int, k: int, budget_pages: int, batch_size: int,
                       scan_guard: bool = True):
    print(f"\n{'='*60}")
    print(f"  FVS ENGINE — Phase 2: Cursor Sandbox")
    print(f"  Budget: {budget_pages} pages  |  Batch: {batch_size}  |  K: {k}  |  In-scan guard: {scan_guard}")
    print(f"{'='*60}\n")

    conn = get_connection()
    if workload_available(conn):
        entries = load_workload(conn, limit=num_queries)
    else:
        print("  ⚠  No filtered workload — running unfiltered queries.")
        entries = [{"tag": None, "query_id": i, "vec": v, "selectivity": None, "correlation": None}
                   for i, v in enumerate(load_query_vectors(num_queries))]

    results = []
    fieldnames = [
        "query_id", "k", "budget_pages", "batch_size",
        "total_latency_ms", "hnsw_rows", "seqscan_rows", "fallback_plan",
        "bailed_out", "max_pages_at_fetch",
        "reroute_reason", "scan_guard", "tag", "kind", "selectivity", "correlation",
    ]

    out_path = Path(__file__).parent.parent / "results" / "phase2_cursor_sandbox.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            for entry in entries:
                tag = entry["tag"]
                q_idx = tag if tag is not None else entry["query_id"]
                vec_lit = vec_to_pg_literal(entry["vec"])

                # ── Call fvs_search() ─────────────────────────────────────
                t0 = time.perf_counter()
                try:
                    apply_hnsw_settings(cur)
                    cur.execute("""
                        SELECT
                            rank, id, image_id, question, answer, category,
                            distance, source, pages_at_fetch, reroute
                        FROM fvs_search(
                            %s::vector,
                            %s,   -- k
                            %s,   -- io_budget
                            %s,   -- batch_size
                            %s,   -- filter tags (NULL = unfiltered)
                            %s    -- in-scan budget guard
                        )
                    """, (vec_lit, k, budget_pages, batch_size, entry.get("filter_tags"), scan_guard))
                    rows = cur.fetchall()
                    conn.rollback()
                except Exception as e:
                    print(f"  ⚠  Query {q_idx}: {e}")
                    conn.rollback()
                    continue

                latency_ms = (time.perf_counter() - t0) * 1000

                outcome      = summarize_reroute(rows)
                hnsw_rows    = outcome["hnsw_rows"]
                seqscan_rows = outcome["fallback_rows"]   # rows from the fallback plan
                max_pages    = max((r["pages_at_fetch"] for r in rows), default=0)
                reason       = outcome["reroute_reason"]
                bailed_out   = outcome["bailed_out"]

                row_summary = {
                    "query_id":         q_idx,
                    "k":                k,
                    "budget_pages":     budget_pages,
                    "batch_size":       batch_size,
                    "total_latency_ms": round(latency_ms, 3),
                    "hnsw_rows":        hnsw_rows,
                    "seqscan_rows":     seqscan_rows,
                    "fallback_plan":    outcome["fallback_plan"],
                    "bailed_out":       bailed_out,
                    "max_pages_at_fetch": max_pages,
                    "reroute_reason":   reason,
                    "scan_guard":       scan_guard,
                    "tag":              tag,
                    "kind":             entry.get("kind"),
                    "selectivity":      entry["selectivity"],
                    "correlation":      entry["correlation"],
                }
                writer.writerow(row_summary)
                results.append(row_summary)

                # Print per-query summary
                bailout_indicator = (
                    f"{Fore.RED}BAILED{Style.RESET_ALL}" if bailed_out
                    else f"{Fore.GREEN}CLEAN {Style.RESET_ALL}"
                )
                print(
                    f"  [{q_idx:03d}] {bailout_indicator} | "
                    f"latency={latency_ms:7.1f}ms | "
                    f"hnsw={hnsw_rows} fallback={seqscan_rows} | "
                    f"pages={max_pages}"
                )

    conn.close()

    # ── Aggregate Summary ─────────────────────────────────────────────────────
    if results:
        import statistics
        bailouts = sum(1 for r in results if r["bailed_out"])
        avg_lat  = statistics.mean(r["total_latency_ms"] for r in results)
        avg_pg   = statistics.mean(r["max_pages_at_fetch"] for r in results)
        print(f"\n  ── Phase 2 Summary ─────────────────────────────────────────")
        print(f"  Queries run       : {len(results)}")
        print(f"  Bailouts triggered: {bailouts} / {len(results)} ({bailouts/len(results)*100:.1f}%)")
        print(f"  Avg latency       : {avg_lat:.1f} ms")
        print(f"  Avg pages read    : {avg_pg:.1f}")
        print(f"\n  ✓ Results saved to: {out_path}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FVS Engine Phase 2 — Cursor Sandbox (hardcoded budget)"
    )
    parser.add_argument("--queries",  type=int, default=20)
    parser.add_argument("--k",        type=int, default=config.DEFAULT_K)
    parser.add_argument("--budget",   type=int, default=config.PHASE2_HARDCODED_BUDGET_PAGES)
    parser.add_argument("--batch",    type=int, default=config.FETCH_BATCH_SIZE)
    parser.add_argument("--no-scan-guard", action="store_true",
                        help="Disable the in-scan budget guard (between-batch checks only)")
    args = parser.parse_args()

    run_cursor_sandbox(
        num_queries=args.queries,
        k=args.k,
        budget_pages=args.budget,
        batch_size=args.batch,
        scan_guard=not args.no_scan_guard,
    )


if __name__ == "__main__":
    main()

