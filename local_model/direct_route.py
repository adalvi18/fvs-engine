"""
Direct routing: skip the engine's overhead when the model is confident. LOCAL ONLY.

  python local_model/direct_route.py [--lo 0.1] [--reps 5]

Policies (p = model's out-of-fold P(index loses), thr = its CV-chosen threshold):
  engine   every query through fvs_search(budget)               (what we had)
  router   p >= thr -> plain exact query (index scans off; PostgreSQL picks
                       seqscan or GIN pre-filter), else plain HNSW query (forced
                       index, NO guard). The engine is never used.
  hybrid   p >= thr -> plain exact; p <= lo -> plain HNSW; in between -> guarded
                       engine with the model's budget.
Upper bound: oracle_direct = the cheapest real plan per query, sent directly.

Measures, per policy: pages (backend counters around the plain query, engine's
own count otherwise), recall@k, and interleaved warm-cache latency vs planner
(probe time included for every model policy). Writes local_model/results/direct_*.csv
"""

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import config
from phase1_oracle.oracle_baseline import set_planner_mode
from phase3_bailout.fvs_engine import OracleBudgetEstimator, get_ground_truth, run_fvs_query
from utils.workload import apply_hnsw_settings, filter_clause, load_workload, vec_to_pg_literal
from local_model.probe import Probe, load_sample

OUT = HERE / "results"
FVS = "SELECT id FROM fvs_search(%s::vector, %s, %s, %s, %s, %s)"


def set_mode(cur, mode):
    if mode == "exact":                       # PostgreSQL picks among the exact plans
        set_planner_mode(cur, "normal")
        cur.execute("SET enable_indexscan = OFF")
    else:
        set_planner_mode(cur, mode)


def plain_sql(ftags):
    return (f"SELECT {config.ID_COLUMN} FROM {config.TABLE_NAME} {filter_clause(ftags)} "
            f"ORDER BY {config.VECTOR_COLUMN} <=> %s::vector LIMIT %s")


def run_plain(conn, ftags, lit, k, mode):
    """-> (ids, pages, ms)"""
    with conn.cursor() as cur:
        apply_hnsw_settings(cur)
        set_mode(cur, mode)
        cur.execute("SELECT fvs_pages_for(fvs_budget_rel_oids())")
        p0 = cur.fetchone()[0]
        t0 = time.perf_counter()
        cur.execute(plain_sql(ftags), (lit, k))
        ids = [r[0] for r in cur.fetchall()]
        ms = (time.perf_counter() - t0) * 1000
        cur.execute("SELECT fvs_pages_for(fvs_budget_rel_oids())")
        pages = cur.fetchone()[0] - p0
    conn.rollback()
    return ids, int(pages), ms


def decide(policy, p, thr, lo):
    if policy == "engine":
        return "engine"
    if p >= thr:
        return "exact"
    if policy == "router" or p <= lo:
        return "force_index"
    return "engine"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default=str(OUT / "oof_budgets_lean.csv"))
    ap.add_argument("--lo", type=float, default=0.1)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--k", type=int, default=config.DEFAULT_K)
    ap.add_argument("--batch", type=int, default=config.FETCH_BATCH_SIZE)
    a = ap.parse_args()
    oof = pd.read_csv(a.oof).set_index("tag")
    o = pd.read_csv(ROOT / config.ORACLE_RESULTS_CSV)
    piv = o.pivot_table(index="tag", columns="mode", values="pages_read")
    plans = ["force_index", "force_seqscan", "force_prefilter"]
    best_mode = piv[plans].idxmin(axis=1)
    best_pages, planner_pages = piv[plans].min(axis=1), piv["normal"]
    orr = OracleBudgetEstimator("route")

    conn = psycopg2.connect(**config.DB_CONFIG)
    conn.autocommit = False
    probe = Probe(load_sample(), lean=True)
    entries = load_workload(conn)
    policies = ["engine", "router", "hybrid"]

    # ── 1. pages + recall ───────────────────────────────────────────────────
    rows = []
    for e in entries:
        lit, ft, tag = vec_to_pg_literal(e["vec"]), e["filter_tags"], e["tag"]
        r = oof.loc[tag]
        gt = get_ground_truth(conn, lit, a.k, ft)
        for pol in policies + ["oracle_direct"]:
            path = best_mode[tag] if pol == "oracle_direct" else decide(pol, r.p_lose, r.threshold, a.lo)
            if path == "engine":
                res = run_fvs_query(conn, e["vec"], a.k, int(r.budget), a.batch, tag, ft, True)
                ids, pages = res["result_ids"], res["max_pages_read"]
            else:
                ids, pages, _ = run_plain(conn, ft, lit, a.k, path)
            rows.append({"tag": tag, "kind": e["kind"], "selectivity": e["selectivity"],
                         "correlation": e["correlation"], "policy": pol, "path": path, "pages": pages,
                         "recall": len(set(ids) & gt) / max(len(gt), 1)})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "direct_pages.csv", index=False)

    ref, best = planner_pages.sum(), best_pages
    ref_regret = (planner_pages - best).clip(lower=0).sum()
    summ = []
    for pol, g in R.groupby("policy"):
        g = g.set_index("tag")
        reg = (g["pages"] - best.loc[g.index]).clip(lower=0).sum()
        summ.append({"policy": pol, "pages_vs_planner_%": (g["pages"].sum() / ref - 1) * 100,
                     "regret_removed_%": (1 - reg / ref_regret) * 100, "recall": g["recall"].mean(),
                     **{f"path_{p}": (g["path"] == p).mean() for p in ["engine", "exact", "force_index"]}})
    S = pd.DataFrame(summ).set_index("policy")

    # ── 2. latency, interleaved ────────────────────────────────────────────
    rng, runs = random.Random(0), []
    for e in entries:
        lit, ft, tag = vec_to_pg_literal(e["vec"]), e["filter_tags"], e["tag"]
        r = oof.loc[tag]
        ctx = {"tag": tag, "filter_tags": ft, "k": a.k, "conn": conn}

        def job(pol):
            def f():
                ms = 0.0
                if pol != "planner" and pol not in ("oracle_direct", "oracle_route_engine"):
                    t0 = time.perf_counter()
                    probe.features(e["vec"], ctx)
                    ms += (time.perf_counter() - t0) * 1000
                if pol == "planner":
                    return run_plain(conn, ft, lit, a.k, "normal")[2]
                if pol == "oracle_direct":
                    return run_plain(conn, ft, lit, a.k, best_mode[tag])[2]
                if pol == "oracle_route_engine":
                    path = "engine"; budget = orr.predict_budget(e["vec"], ctx)
                else:
                    path, budget = decide(pol, r.p_lose, r.threshold, a.lo), int(r.budget)
                if path == "engine":
                    with conn.cursor() as cur:
                        apply_hnsw_settings(cur)
                        t0 = time.perf_counter()
                        cur.execute(FVS, (lit, a.k, budget, a.batch, ft, True))
                        cur.fetchall()
                        ms += (time.perf_counter() - t0) * 1000
                    conn.rollback()
                    return ms
                return ms + run_plain(conn, ft, lit, a.k, path)[2]
            return f

        jobs = {p: job(p) for p in ["planner", "engine", "router", "hybrid", "oracle_direct", "oracle_route_engine"]}
        names = list(jobs)
        for rep in range(a.reps + 1):
            rng.shuffle(names)
            for n in names:
                ms = jobs[n]()
                if rep:
                    runs.append({"tag": tag, "policy": n, "rep": rep, "ms": ms})
    conn.close()
    T = pd.DataFrame(runs)
    T.to_csv(OUT / "direct_timing_runs.csv", index=False)
    pq = T.groupby(["tag", "policy"])["ms"].median().unstack()
    brng, lat = np.random.default_rng(0), []
    for p in pq.columns:
        d = (pq[p] - pq["planner"]).values
        bs = d[brng.integers(0, len(d), (2000, len(d)))].mean(1)
        lat.append({"policy": p, "mean_ms": pq[p].mean(), "diff_vs_planner_ms": d.mean(),
                    "ci_lo": np.quantile(bs, .025), "ci_hi": np.quantile(bs, .975)})
    L = pd.DataFrame(lat).set_index("policy").sort_values("mean_ms")
    S.round(3).to_csv(OUT / "direct_summary_pages.csv")
    L.round(4).to_csv(OUT / "direct_summary_latency.csv")
    pd.set_option("display.width", 200)
    print("\n  Pages / regret / recall, and which path each policy took:")
    print(S.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n  Warm-cache latency vs planner (probe included for model policies):")
    print(L.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
