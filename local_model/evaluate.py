"""
End-to-end evaluation of the GBDT budget model (LOCAL ONLY).

  python local_model/evaluate.py [--oof local_model/results/oof_budgets.csv] [--name model]
                                 [--timing-reps 5]

1. Pages + recall: runs the real engine (fvs_search) on every workload entry
   with its OUT-OF-FOLD budget. Pages = engine pages + probe pages.
2. Comparison with PostgreSQL and the existing engine variants (results/phase3_*.csv),
   scored like Phase 4: pages vs planner, regret vs best plan, recall.
3. Latency: interleaved timing (like phase4_benchmark/timing_harness.py) of
   planner vs engine+model (probe run live, its time included) vs the other
   engine budget sources, paired bootstrap CI vs planner.

Writes only into local_model/results/ (the tracked results/ is never touched).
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
from phase3_bailout.fvs_engine import (OracleBudgetEstimator, PlannerEstimateBudgetEstimator,
                                       get_ground_truth, run_fvs_query)
from phase4_benchmark.timing_harness import time_one
from utils.workload import filter_clause, load_workload, vec_to_pg_literal
from local_model.probe import Probe, load_sample

OUT = HERE / "results"


def engine_pass(oof: pd.DataFrame, k: int, batch: int, name: str) -> pd.DataFrame:
    conn = psycopg2.connect(**config.DB_CONFIG)
    conn.autocommit = False
    budgets = oof.set_index("tag")
    rows = []
    for e in load_workload(conn):
        b = budgets.loc[e["tag"]]
        r = run_fvs_query(conn, e["vec"], k, int(b.budget), batch, e["tag"], e["filter_tags"], True)
        gt = get_ground_truth(conn, vec_to_pg_literal(e["vec"]), k, e["filter_tags"])
        rows.append({"tag": e["tag"], "kind": e["kind"], "selectivity": e["selectivity"],
                     "correlation": e["correlation"], "budget": int(b.budget),
                     "engine_pages": r["max_pages_read"], "probe_pages": int(b.probe_pages),
                     "pages_read": r["max_pages_read"] + int(b.probe_pages),
                     "recall_at_k": len(set(r["result_ids"]) & gt) / max(len(gt), 1),
                     "reroute_reason": r["reroute_reason"]})
    conn.close()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"engine_{name}.csv", index=False)
    return df


def compare(model: pd.DataFrame, name: str) -> pd.DataFrame:
    o = pd.read_csv(ROOT / config.ORACLE_RESULTS_CSV)
    plans = o[o["mode"].isin(["force_index", "force_seqscan", "force_prefilter"])]
    best = plans.groupby("tag")["pages_read"].min()
    cells = model[["tag", "kind", "selectivity", "correlation"]]
    frames = {"PostgreSQL (planner)": o[o["mode"] == "normal"][["tag", "pages_read", "recall_at_k"]]}
    for v, lab in [("planner_estimate", "Engine + PostgreSQL estimate (no ML)"),
                   ("oracle_budget", "Engine + perfect budget"),
                   ("oracle_route", "Engine + perfect routing")]:
        p = ROOT / "results" / f"phase3_{v}.csv"
        if p.exists():
            frames[lab] = pd.read_csv(p).rename(columns={"max_pages_read": "pages_read"})[
                ["tag", "pages_read", "recall_at_k"]]
    frames[f"Engine + GBDT model ({name})"] = model[["tag", "pages_read", "recall_at_k"]]
    rows, by_cell = [], []
    ref = frames["PostgreSQL (planner)"].set_index("tag")["pages_read"]
    ref_regret = (ref - best).clip(lower=0).sum()
    for lab, f in frames.items():
        f = f.set_index("tag")
        regret = (f["pages_read"] - best).clip(lower=0)
        rows.append({"approach": lab, "total_pages": f["pages_read"].sum(),
                     "pages_vs_planner_%": (f["pages_read"].sum() / ref.sum() - 1) * 100,
                     "regret_pages": regret.sum(),
                     "regret_removed_%": (1 - regret.sum() / ref_regret) * 100,
                     "recall": f["recall_at_k"].mean()})
        c = cells.merge(f.reset_index(), on="tag")
        c["approach"] = lab
        by_cell.append(c)
    s = pd.DataFrame(rows).set_index("approach")
    s.round(3).to_csv(OUT / f"compare_{name}.csv")
    bc = (pd.concat(by_cell).groupby(["approach", "kind", "selectivity", "correlation"])
          [["pages_read", "recall_at_k"]].mean().reset_index())
    bc.round(3).to_csv(OUT / f"compare_by_cell_{name}.csv", index=False)
    return s, bc


def timing(oof: pd.DataFrame, k: int, batch: int, reps: int, name: str, seed: int = 0,
           lean: bool = False):
    conn = psycopg2.connect(**config.DB_CONFIG)
    conn.autocommit = False
    probe = Probe(load_sample(), lean=lean)
    pe, ob, orr = PlannerEstimateBudgetEstimator(), OracleBudgetEstimator("budget"), OracleBudgetEstimator("route")
    budgets = oof.set_index("tag")["budget"]
    rng = random.Random(seed)
    fvs_sql = "SELECT id FROM fvs_search(%s::vector, %s, %s, %s, %s, %s)"
    runs = []
    entries = load_workload(conn)
    t_start = time.time()
    for qi, e in enumerate(entries):
        lit, ftags = vec_to_pg_literal(e["vec"]), e["filter_tags"]
        ctx = {"tag": e["tag"], "filter_tags": ftags, "k": k, "conn": conn}
        plain = (f"SELECT {config.ID_COLUMN} FROM {config.TABLE_NAME} {filter_clause(ftags)} "
                 f"ORDER BY {config.VECTOR_COLUMN} <=> %s::vector LIMIT %s")

        def model_job():
            t0 = time.perf_counter()
            probe.features(e["vec"], ctx)            # live probe, timed (budget itself = OOF)
            ms = (time.perf_counter() - t0) * 1000
            return ms + time_one(conn, fvs_sql, (lit, k, int(budgets[e["tag"]]), batch, ftags, True), None)

        def pe_job():
            t0 = time.perf_counter()
            b = pe.predict_budget(e["vec"], ctx)     # its EXPLAIN is part of its cost too
            ms = (time.perf_counter() - t0) * 1000
            return ms + time_one(conn, fvs_sql, (lit, k, b, batch, ftags, True), None)

        jobs = {
            "planner": lambda: time_one(conn, plain, (lit, k), "normal"),
            "fvs:model": model_job,
            "fvs:planner_estimate": pe_job,
            "fvs:oracle_budget": lambda: time_one(conn, fvs_sql, (lit, k, ob.predict_budget(e["vec"], ctx),
                                                                  batch, ftags, True), None),
            "fvs:oracle_route": lambda: time_one(conn, fvs_sql, (lit, k, orr.predict_budget(e["vec"], ctx),
                                                                 batch, ftags, True), None),
        }
        names = list(jobs)
        for rep in range(reps + 1):
            rng.shuffle(names)
            for n in names:
                ms = jobs[n]()
                if rep:
                    runs.append({"tag": e["tag"], "kind": e["kind"], "selectivity": e["selectivity"],
                                 "correlation": e["correlation"], "approach": n, "rep": rep, "latency_ms": ms})
        if (qi + 1) % 100 == 0:
            print(f"    timing {qi + 1}/{len(entries)} ({time.time() - t_start:.0f}s)")
    conn.close()
    r = pd.DataFrame(runs)
    r.to_csv(OUT / f"timing_runs_{name}.csv", index=False)
    pq = r.groupby(["tag", "approach"])["latency_ms"].median().unstack()
    boot_rng = np.random.default_rng(0)
    out = []
    for a in pq.columns:
        d = (pq[a] - pq["planner"]).values
        bs = d[boot_rng.integers(0, len(d), (2000, len(d)))].mean(1)
        out.append({"approach": a, "mean_ms": pq[a].mean(), "p95_ms": pq[a].quantile(.95),
                    "diff_vs_planner_ms": d.mean(), "ci_lo": np.quantile(bs, .025),
                    "ci_hi": np.quantile(bs, .975), "faster_share": (d < 0).mean()})
    t = pd.DataFrame(out).set_index("approach").sort_values("mean_ms")
    t.round(4).to_csv(OUT / f"timing_summary_{name}.csv")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default=str(HERE / "results" / "oof_budgets.csv"))
    ap.add_argument("--name", default="model")
    ap.add_argument("--k", type=int, default=config.DEFAULT_K)
    ap.add_argument("--batch", type=int, default=config.FETCH_BATCH_SIZE)
    ap.add_argument("--timing-reps", type=int, default=5)
    ap.add_argument("--skip-engine", action="store_true")
    ap.add_argument("--lean", action="store_true", help="time the lean (no-EXPLAIN) probe")
    a = ap.parse_args()
    oof = pd.read_csv(a.oof)
    OUT.mkdir(exist_ok=True)

    model = (pd.read_csv(OUT / f"engine_{a.name}.csv") if a.skip_engine
             else engine_pass(oof, a.k, a.batch, a.name))
    s, bc = compare(model, a.name)
    pd.set_option("display.width", 200)
    print("\n  Pages / regret / recall (600 entries):")
    print(s.to_string(float_format=lambda v: f"{v:,.2f}"))
    hard = bc[(bc.kind == "conjunction") & (bc.correlation == "negative")]
    print("\n  Hard cell (two-tag, 1%, negative):")
    print(hard[["approach", "pages_read", "recall_at_k"]].to_string(index=False))
    print(f"\n  Probe cost: median {oof.probe_ms.median():.2f} ms, max {oof.probe_pages.max()} pages")
    if a.timing_reps:
        t = timing(oof, a.k, a.batch, a.timing_reps, a.name, lean=a.lean)
        print("\n  Warm-cache latency, paired vs planner (probe time included for the model):")
        print(t.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
