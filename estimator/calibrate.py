"""Pick the safety margins on the VALIDATION split, using the offline simulator.

The models predict pages and rows. The adaptive function needs
    budget    = predicted pages (or rows) * budget_margin
    fetch_cap = predicted rows * cap_margin
Margins are chosen per variant (l2 / quantile), per budget unit (pages / rows) AND per
filter_max (selectivity is known upfront from the query, unlike correlation) as the pair
with the lowest mean latency whose violation rate (share of queries below the recall
target) stays at or under estimator.max_violation. If none qualifies, the lowest violation
wins. The 'rows' unit is the NDC-style budget used for the RQ4 comparison.

Per-filter_max margins exist because one global margin is governed by whatever is best on
average, which a cheap/easy selectivity can dominate; the hard regimes (low selectivity,
negative correlation) need their own, often tighter, margin to bail out before paying
almost as much as the fallback costs anyway. See docs/RESULTS.md.

`estimator.cost_buckets` (config.yaml) splits each filter_max group further, into that
many buckets of the model's OWN predicted cost (equal-count, like quantiles). This is a
serve-time-legitimate proxy for "easy vs hard query" that doesn't require knowing the
true correlation label (which the method cannot see online) -- a high predicted cost
already correlates strongly with the negative-correlation, hard-to-bail-correctly cases.
1 bucket reproduces the plain filter_max-only grouping exactly.

`estimator.cost_buckets_rows` overrides the bucket count for the 'rows' unit specifically
(default: same as cost_buckets). Since the in-scan guard change (docs/RESULTS.md,
2026-11-30), the rows label has collapsed to near-constant for most queries, so bucketing
it splits noise into separate cells -- including, in one observed case, an empty bucket
-- instead of pooling for a stable margin estimate. Defaults to 1 unless set otherwise.

The margin is picked to minimize `estimator.calibration_objective` (config.yaml), either
"mean_ms" or "p95_ms". Mean latency is what most report tables show, but a margin chosen
on mean alone can leave the tail (the queries that are actually slow) untouched, since the
mean is dominated by the many cheap queries. p95_ms picks the margin that is best for the
slow tail instead, at the cost of maybe being a little worse on average.

Run:  python -m estimator.calibrate   -> calibration.json, calibration_grid.csv
"""
import itertools
import json

import joblib
import numpy as np
import pandas as pd

from common import artifacts_dir, load_config
from estimator.train import load_table, predict_costs

# --- offline simulator (was its own file, estimator/simulate.py, merged in 2026-12-01:
# only calibrate.py ever imported it, so a separate file bought nothing). ---
#
# Replays what adaptive_vector_search() would have done from an Oracle trace, driven by
# the trace of a query (pages, rows, valid count, recall after every batch), which already
# contains everything the adaptive loop would see. Mirrors the loop in
# db/05_adaptive_search.sql, check order included:
#     1. rows_fetched >= cap and valid_found >= k   -> stop, return the HNSW result
#     2. used > budget (or the trace ended)         -> bail out to the pre-filter plan
# Bailout cost = cost up to that batch + the measured cost of the prefilter path.
#
# Limits: trace timings include logging overhead, so treat simulated milliseconds as a
# guide and confirm the final numbers with real runs (harness/run_adaptive.py).

TRACE_COLS = ["rows_fetched", "valid_found", "pages", "elapsed_ms", "recall"]


def index_traces(traces):
    """qid -> dict of numpy arrays, one entry per batch, in batch order."""
    out = {}
    for qid, g in traces.sort_values(["qid", "batch_no"]).groupby("qid"):
        out[qid] = {c: g[c].to_numpy() for c in TRACE_COLS}
    return out


def fallback_table(runs):
    """qid -> cost and recall of the prefilter path (the bailout target)."""
    pf = runs[runs["path"] == "prefilter"].set_index("qid")
    return {qid: {"pages": r.pages, "ms": r.ms, "recall": r.recall} for qid, r in pf.iterrows()}


def simulate_query(t, fallback, budget, cap, k, unit):
    used = t["pages"] if unit == "pages" else t["rows_fetched"]
    stop = (t["rows_fetched"] >= cap) & (t["valid_found"] >= k)
    over = used > budget
    last = len(used) - 1
    stop_i = int(np.argmax(stop)) if stop.any() else None
    bail_i = int(np.argmax(over)) if over.any() else last   # trace ended: cursor exhausted
    if stop_i is not None and stop_i <= bail_i:
        return {"bailed": False, "pages": t["pages"][stop_i],
                "ms": t["elapsed_ms"][stop_i], "recall": t["recall"][stop_i]}
    return {"bailed": True, "pages": t["pages"][bail_i] + fallback["pages"],
            "ms": t["elapsed_ms"][bail_i] + fallback["ms"], "recall": fallback["recall"]}


def simulate_all(trace_idx, fallbacks, qids, budgets, caps, k, unit):
    """Simulate many queries. budgets and caps are arrays aligned with qids."""
    rows = []
    for qid, budget, cap in zip(qids, budgets, caps):
        res = simulate_query(trace_idx[qid], fallbacks[qid], budget, cap, k, unit)
        res["qid"] = qid
        rows.append(res)
    return pd.DataFrame(rows)

# --- end offline simulator ---


def bucket_edges(values, n_buckets):
    """n_buckets-1 interior quantile edges. 1 bucket -> no edges, everyone in bucket 0."""
    if n_buckets <= 1:
        return []
    qs = np.linspace(0, 1, n_buckets + 1)[1:-1]
    return np.quantile(values, qs).tolist()


def main():
    cfg = load_config()
    k, target = cfg["workload"]["k"], cfg["workload"]["recall_target"]
    est = cfg["estimator"]
    art = artifacts_dir(cfg)
    n_buckets_by_unit = {
        "pages": est.get("cost_buckets", 1),
        "rows": est.get("cost_buckets_rows", est.get("cost_buckets", 1)),
    }

    models = joblib.load(art / "models.joblib")
    val = load_table(art)
    val = val[val["split"] == "val"].reset_index(drop=True)
    preds = predict_costs(models, val)
    trace_idx = index_traces(pd.read_parquet(art / "traces.parquet"))
    fallbacks = fallback_table(pd.read_parquet(art / "runs.parquet"))

    fmax_of_qid = val.set_index("qid")["filter_max"]
    fmax_s = val.set_index("qid")["filter_max"]

    grid_rows = []
    edges_by_variant_unit = {}
    for variant, unit in itertools.product(("l2", "quantile"), ("pages", "rows")):
        base_budget = preds[f"pred_{unit}_{variant}"].to_numpy()
        base_cap = preds[f"pred_rows_{variant}"].to_numpy()
        n_buckets = n_buckets_by_unit[unit]

        budget_of_qid = pd.Series(base_budget, index=val["qid"].to_numpy())
        edges_by_fmax, bucket_of_qid = {}, pd.Series(0, index=val["qid"].to_numpy())
        for fmax, qids in fmax_s.groupby(fmax_s).groups.items():
            group_vals = budget_of_qid.loc[qids].to_numpy()
            edges = bucket_edges(group_vals, n_buckets)
            edges_by_fmax[int(fmax)] = edges
            bucket_of_qid.loc[qids] = [int(np.searchsorted(edges, v)) for v in group_vals]
        edges_by_variant_unit[(variant, unit)] = edges_by_fmax

        for mb, mc in itertools.product(est["margin_grid"], est["cap_margin_grid"]):
            sim = simulate_all(trace_idx, fallbacks, val["qid"].to_numpy(),
                               base_budget * mb, base_cap * mc, k, unit)
            sim["filter_max"] = sim["qid"].map(fmax_of_qid)
            sim["cost_bucket"] = sim["qid"].map(bucket_of_qid)
            for (fmax, bucket), g in sim.groupby(["filter_max", "cost_bucket"]):
                grid_rows.append({"variant": variant, "unit": unit, "filter_max": int(fmax),
                                  "cost_bucket": int(bucket), "n": len(g),
                                  "budget_margin": mb, "cap_margin": mc, "mean_ms": g["ms"].mean(),
                                  "p95_ms": g["ms"].quantile(0.95), "p99_ms": g["ms"].quantile(0.99),
                                  "mean_pages": g["pages"].mean(),
                                  "violation": float((g["recall"] < target).mean()),
                                  "bail_rate": float(g["bailed"].mean())})

    grid = pd.DataFrame(grid_rows)
    grid.to_csv(art / "calibration_grid.csv", index=False)

    objective = est.get("calibration_objective", "mean_ms")
    best = {}
    for (variant, unit, fmax, bucket), g in grid.groupby(
            ["variant", "unit", "filter_max", "cost_bucket"]):
        ok = g[g["violation"] <= est["max_violation"]]
        pick = ok.nsmallest(1, objective) if len(ok) else g.nsmallest(1, "violation")
        row = pick.iloc[0]
        fmax_node = best.setdefault(variant, {}).setdefault(unit, {}).setdefault(str(fmax), {
            "quartile_edges": edges_by_variant_unit[(variant, unit)][fmax], "buckets": {}})
        fmax_node["buckets"][str(bucket)] = {
            "n": int(row["n"]),
            "budget_margin": float(row["budget_margin"]), "cap_margin": float(row["cap_margin"]),
            "val_mean_ms": float(row["mean_ms"]), "val_p95_ms": float(row["p95_ms"]),
            "val_p99_ms": float(row["p99_ms"]), "val_violation": float(row["violation"]),
            "met_target": bool(len(ok))}
    (art / "calibration.json").write_text(json.dumps(best, indent=2))
    print(f"calibration_objective = {objective}, cost_buckets = {n_buckets_by_unit}")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
