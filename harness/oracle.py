"""The Oracle harness (the Judge).

For every query it
  1. computes the exact top-k among rows that pass the filter (ground truth),
  2. runs every non-adaptive execution path and records pages, latency and recall,
  3. runs trace_search() once (HNSW cursor to completion) and records ONE ROW PER BATCH
     with the recall reached so far.

Outputs (data/artifacts/):
  runs.parquet    qid, path, ms, pages, recall, n_rows
  traces.parquet  qid, batch_no, rows_fetched, valid_found, pages, elapsed_ms, recall

The Estimator's labels come from traces.parquet, the regret numbers from runs.parquet.

Run:  python -m harness.oracle
      python -m harness.oracle --limit 20 --trace-max-rows 3000    # quick check
"""
import argparse
import statistics

import numpy as np
import pandas as pd

from common import artifacts_dir, connect, load_config, recall_at_k, run_measured, vec_literal

# forces the HNSW index scan: the planner would otherwise pick a B-tree plan plus a sort
FORCE_HNSW = ["SET LOCAL enable_seqscan = off", "SET LOCAL enable_bitmapscan = off",
              "SET LOCAL enable_sort = off"]
POST_SQL = ("SELECT id FROM items WHERE age_bucket < %(f)s "
            "ORDER BY embedding <-> %(q)s::vector LIMIT %(k)s")
PREFILTER_SQL = "SELECT item_id FROM prefilter_search(%(q)s::vector, %(k)s, %(f)s)"


def path_specs(cfg):
    """name -> (setup statements, sql). The planner is left free only in native_default."""
    specs = {
        "native_default": (["SET LOCAL hnsw.iterative_scan = relaxed_order",
                            "SET LOCAL hnsw.max_scan_tuples = 20000"], POST_SQL),
        "prefilter": ([], PREFILTER_SQL),
    }
    for ef in cfg["baselines"]["native_post_ef_search"]:
        specs[f"hnsw_post_ef{ef}"] = (FORCE_HNSW + ["SET LOCAL hnsw.iterative_scan = off",
                                                    f"SET LOCAL hnsw.ef_search = {int(ef)}"], POST_SQL)
    return specs


def exact_topk(table, age, qvec, filter_max, k):
    """Exact ids of the k nearest rows that pass the filter. Vectors are unit norm, so the
    largest inner product is the smallest L2 distance."""
    ok = np.flatnonzero(age < filter_max)
    scores = table[ok] @ qvec
    best = np.argpartition(-scores, min(k, len(ok) - 1))[:k]
    return ok[best[np.argsort(-scores[best])]].tolist()


def run_path(conn, specs, path, q_lit, filter_max, k, repeats):
    """Run one path `repeats` times. Pages come from the first run, latency is the median."""
    setup, sql = specs[path]
    params = {"q": q_lit, "k": k, "f": filter_max}
    times, ids, pages = [], None, None
    for _ in range(repeats):
        rows, p, ms, _ = run_measured(conn, sql, params, setup=setup)
        times.append(ms)
        if ids is None:
            ids, pages = [r[0] for r in rows], p
    return ids, pages, statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, help="max queries per (selectivity, correlation, split)")
    ap.add_argument("--trace-max-rows", type=int)
    args = ap.parse_args()

    cfg = load_config()
    k = cfg["workload"]["k"]
    sc = cfg["search"]
    max_rows = args.trace_max_rows or sc["trace_max_rows"]
    art = artifacts_dir(cfg)

    table = np.load(art / "table_vectors.npy")
    age = np.load(art / "table_age.npy")
    q_vecs = np.load(art / "query_vecs.npy")
    queries = pd.read_parquet(art / "queries.parquet")
    queries = queries[queries["split"].isin(args.splits)]
    if args.limit:
        queries = queries.groupby(["selectivity", "correlation", "split"]).head(args.limit)

    conn = connect(cfg)
    specs = path_specs(cfg)
    run_rows, trace_rows = [], []

    for n, q in enumerate(queries.itertuples(index=False), start=1):
        qvec = q_vecs[q.qidx]
        q_lit = vec_literal(qvec)
        truth = exact_topk(table, age, qvec, q.filter_max, k)

        for path in specs:
            ids, pages, ms = run_path(conn, specs, path, q_lit, q.filter_max, k, sc["repeats"])
            run_rows.append({"qid": q.qid, "path": path, "ms": ms, "pages": pages,
                             "recall": recall_at_k(ids, truth, k), "n_rows": len(ids)})

        rows, _, _, _ = run_measured(
            conn,
            "SELECT batch_no, rows_fetched, valid_found, pages, elapsed_ms, topk_ids "
            "FROM trace_search(%s::vector, %s, %s, %s, %s)",
            (q_lit, k, q.filter_max, sc["batch_size"], max_rows))
        for b, n_fetched, n_valid, pages, ms, topk in rows:
            trace_rows.append({"qid": q.qid, "batch_no": b, "rows_fetched": n_fetched,
                               "valid_found": n_valid, "pages": pages, "elapsed_ms": ms,
                               "recall": recall_at_k(topk or [], truth, k)})
        if n % 25 == 0:
            print(f"  {n}/{len(queries)} queries")

    pd.DataFrame(run_rows).to_parquet(art / "runs.parquet", index=False)
    pd.DataFrame(trace_rows).to_parquet(art / "traces.parquet", index=False)
    print(f"wrote runs.parquet ({len(run_rows)} rows) and traces.parquet ({len(trace_rows)} rows)")


if __name__ == "__main__":
    main()
