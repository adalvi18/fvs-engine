"""Run the REAL adaptive function on the test queries (final numbers for the report).

Methods, all using the margins found by estimator.calibrate:
    adaptive_pages_<variant>   page budget + fetch cap + bailout            (our method)
    adaptive_rows_<variant>    row budget (NDC-style proxy) + fetch cap + bailout   (RQ4)
    stop_only_<variant>        fetch cap only, no bailout                    (ablation)
<variant> is l2 or quantile.

Latency and pages include the probe, because the probe is part of the method's cost.

Run:  python -m harness.run_adaptive --variant quantile   -> adaptive_runs.parquet
"""
import argparse
import json
import statistics

import joblib
import numpy as np
import pandas as pd

from common import artifacts_dir, connect, load_config, recall_at_k, run_measured, vec_literal
from estimator.train import load_table, predict_costs
from harness.oracle import exact_topk

SQL = ("SELECT item_id FROM adaptive_vector_search(%s::vector, %s, %s, %s, %s, %s, %s)")
PREFILTER_SQL = "SELECT item_id FROM prefilter_search(%s::vector, %s, %s)"
NO_BUDGET = 10**12
ROUTE_TO_FALLBACK = {"adaptive_pages", "adaptive_rows"}  # stop_only is the no-bailout ablation


def estimate_fallback_pages(conn, data, q_vecs, k, repeats, n_samples=3):
    """Per filter_max, the real page cost of prefilter_search, from a few live sample
    queries (NOT from the Oracle's runs.parquet, which the method cannot see at run time).
    Pages scale with how many rows pass the filter, not with the query vector, so a few
    samples per filter_max are enough (see phase_map: prefilter pages barely vary with
    correlation at a fixed selectivity)."""
    out = {}
    for filter_max, g in data.groupby("filter_max"):
        sample_pages, sample_ms = [], []
        for r in g.head(n_samples).itertuples(index=False):
            q_lit = vec_literal(q_vecs[r.qidx])
            times, first_pages = [], None
            for _ in range(repeats):
                _, p, ms, _ = run_measured(conn, PREFILTER_SQL, (q_lit, k, filter_max))
                times.append(ms)
                if first_pages is None:
                    first_pages = p
            sample_pages.append(first_pages)
            sample_ms.append(statistics.median(times))
        out[filter_max] = {"pages": statistics.mean(sample_pages), "ms": statistics.mean(sample_ms)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["l2", "quantile"], default="quantile")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, help="max queries per (selectivity, correlation)")
    args = ap.parse_args()

    cfg = load_config()
    k, bs = cfg["workload"]["k"], cfg["search"]["batch_size"]
    art = artifacts_dir(cfg)
    cal = json.loads((art / "calibration.json").read_text())[args.variant]  # unit -> filter_max -> margins

    data = load_table(art)
    data = data[data["split"] == args.split].reset_index(drop=True)
    if args.limit:
        data = data.groupby(["selectivity", "correlation"]).head(args.limit).reset_index(drop=True)
    preds = predict_costs(joblib.load(art / "models.joblib"), data)
    data = data.merge(preds, on="qid")

    table, age = np.load(art / "table_vectors.npy"), np.load(art / "table_age.npy")
    q_vecs = np.load(art / "query_vecs.npy")
    conn = connect(cfg)

    fallback = estimate_fallback_pages(conn, data, q_vecs, k, cfg["search"]["repeats"])
    print("fallback (prefilter) page cost per filter_max:",
          {f: round(v["pages"]) for f, v in fallback.items()})

    out = []
    for r in data.itertuples(index=False):
        qvec = q_vecs[r.qidx]
        q_lit = vec_literal(qvec)
        truth = exact_topk(table, age, qvec, r.filter_max, k)
        fmax_key = str(r.filter_max)
        pred_pages = getattr(r, f"pred_pages_{args.variant}")
        pred_rows = getattr(r, f"pred_rows_{args.variant}")
        pages_node, rows_node = cal["pages"][fmax_key], cal["rows"][fmax_key]
        pages_bucket = np.searchsorted(pages_node["quartile_edges"], pred_pages)
        rows_bucket = np.searchsorted(rows_node["quartile_edges"], pred_rows)
        pages_cfg = pages_node["buckets"][str(int(pages_bucket))]
        rows_cfg = rows_node["buckets"][str(int(rows_bucket))]

        methods = {
            "adaptive_pages": (int(pred_pages * pages_cfg["budget_margin"]),
                               int(pred_rows * pages_cfg["cap_margin"]), "pages"),
            "adaptive_rows": (int(pred_rows * rows_cfg["budget_margin"]),
                              int(pred_rows * rows_cfg["cap_margin"]), "rows"),
            "stop_only": (NO_BUDGET, int(pred_rows * rows_cfg["cap_margin"]), "pages"),
        }
        fb = fallback[r.filter_max]
        for name, (budget, cap, unit) in methods.items():
            # predicted HNSW cost already exceeds the known fallback cost: an HNSW probe-
            # and-walk can only approach the fallback's cost here, never beat it, so skip
            # straight to prefilter instead of opening the cursor at all.
            if name in ROUTE_TO_FALLBACK and pred_pages > fb["pages"]:
                times, ids, pages = [], None, None
                for _ in range(cfg["search"]["repeats"]):
                    rows, p, ms, _ = run_measured(conn, PREFILTER_SQL, (q_lit, k, r.filter_max))
                    times.append(ms)
                    if ids is None:
                        ids, pages = [x[0] for x in rows], p
                out.append({"qid": r.qid, "path": f"{name}_{args.variant}",
                            "ms": statistics.median(times) + r.probe_ms,
                            "pages": pages + r.probe_pages,
                            "recall": recall_at_k(ids, truth, k), "bailed": True})
                continue

            times, ids, pages, bailed = [], None, None, None
            for _ in range(cfg["search"]["repeats"]):
                rows, p, ms, st = run_measured(
                    conn, SQL, (q_lit, k, r.filter_max, budget, cap, bs, unit),
                    stat_gucs=("vduo.bailed",))
                times.append(ms)
                if ids is None:
                    ids, pages, bailed = [x[0] for x in rows], p, st["vduo.bailed"] == "t"
            out.append({"qid": r.qid, "path": f"{name}_{args.variant}",
                        "ms": statistics.median(times) + r.probe_ms,
                        "pages": pages + r.probe_pages,
                        "recall": recall_at_k(ids, truth, k), "bailed": bailed})

    pd.DataFrame(out).to_parquet(art / "adaptive_runs.parquet", index=False)
    print(f"wrote adaptive_runs.parquet ({len(out)} rows)")


if __name__ == "__main__":
    main()
