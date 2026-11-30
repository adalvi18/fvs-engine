"""
Phase 4 — Sensitivity Checks for the Two-Tag (Hard-to-Estimate) Workload
=========================================================================
Do the headline results survive changing the settings that were picked by
hand? Each check varies ONE setting away from the default and reruns the
150 two-tag queries:

    tag frequency  each broad tag on 20 / 30 / 40% of rows
                   (planner estimates freq² = 4 / 9 / 16% matching)
    overlap        rows matching both tags: 0.5 / 1 / 2 / 5%
    K              results requested: 10 / 50
    seed           workload random seed: 42 / 7
    rebuild        same settings, HNSW index rebuilt: 1 / 2 / 3. pgvector's
                   build is not deterministic (random graph levels), so this
                   is the noise floor: smaller changes elsewhere aren't real.

For every query it measures pages read and recall (both deterministic for a
given layout, so no repetition is needed) for:

    planner          stock PostgreSQL (its own plan choice)
    force_index / force_seqscan / force_prefilter   (best plan = cheapest)
    pgv_cap2000      PostgreSQL + pgvector 2K-tuple scan cap
    fvs:planner_estimate   engine, budget = PostgreSQL's cost estimate (no ML)
    fvs:oracle_budget      engine, perfect budget        (upper bound)
    fvs:oracle_route       engine, perfect routing       (upper bound)

Each changed setting regenerates the workload (generate_workload.py, ~20 s).
At the end the DEFAULT workload is regenerated, so the main results stay
valid.

Outputs
  results/sensitivity_runs.csv     one row per (setting, query, approach)
  results/sensitivity_summary.csv  per (setting, correlation, approach)
  results/plots/fig7_sensitivity.png

Usage
  python phase4_benchmark/sensitivity.py
  python phase4_benchmark/sensitivity.py --plots-only
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import numpy as np
import pandas as pd
import psycopg2

from phase1_oracle.oracle_baseline import run_single_trial
from phase3_bailout.budget_bridge import clamp_budget
from phase3_bailout.fvs_engine import PlannerEstimateBudgetEstimator, run_fvs_query
from utils.workload import exact_topk, load_workload, vec_to_pg_literal

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

DEFAULT = dict(seed=config.WORKLOAD_SEED, overlap=config.WORKLOAD_CONJ_SELECTIVITY,
               tag_freq=config.WORKLOAD_CONJ_TAG_FREQ, k=config.DEFAULT_K, rebuild=1)

# (parameter, values); every other parameter stays at DEFAULT
CHECKS = [
    ("tag_freq", [0.20, 0.30, 0.40]),
    ("overlap",  [0.005, 0.01, 0.02, 0.05]),
    ("k",        [10, 50]),
    ("seed",     [42, 7]),
    ("rebuild",  [1, 2, 3]),
]
PARAM_LABEL = {"tag_freq": "Each tag's share of rows", "overlap": "Rows matching both tags",
               "k": "Results requested (K)", "seed": "Workload random seed",
               "rebuild": "Index rebuild (same settings)"}

PLAN_MODES = ["normal", "force_index", "force_seqscan", "force_prefilter", "pgv_cap2000"]


def regenerate(seed: int, overlap: float, tag_freq: float):
    cmd = [sys.executable, str(ROOT / "phase1_oracle" / "generate_workload.py"),
           "--seed", str(seed), "--conj-selectivity", str(overlap), "--conj-tag-freq", str(tag_freq)]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"❌  generate_workload failed:\n{r.stdout}\n{r.stderr}")
    print(f"    regenerated workload (seed={seed}, overlap={overlap:g}, tag_freq={tag_freq:g}) "
          f"in {time.time() - t0:.0f}s")


def measure(conn, k: int, setting: dict) -> list[dict]:
    """All approaches on every two-tag entry of the current workload."""
    entries = [e for e in load_workload(conn) if e["kind"] == "conjunction"]
    est = PlannerEstimateBudgetEstimator()
    rows = []
    for e in entries:
        vec_lit, ftags = vec_to_pg_literal(e["vec"]), e["filter_tags"]
        with conn.cursor() as cur:
            gt = exact_topk(cur, vec_lit, k, ftags)
        conn.rollback()

        pages = {}
        for mode in PLAN_MODES:
            with conn.cursor() as cur:
                r = run_single_trial(cur, vec_lit, k, mode, gt, ftags)
            conn.rollback()
            name = "planner" if mode == "normal" else mode
            pages[name] = r["pages_read"]
            rows.append(dict(approach=name, pages=r["pages_read"], recall=r["recall_at_k"],
                             rows=r["rows_fetched"]))

        fallback = min(pages["force_seqscan"], pages["force_prefilter"])
        budgets = {
            "fvs:planner_estimate": est.predict_budget(e["vec"], {"filter_tags": ftags, "k": k, "conn": conn}),
            "fvs:oracle_budget":    clamp_budget(fallback),
            "fvs:oracle_route":     0 if fallback < pages["force_index"] else config.BUDGET_MAX_PAGES,
        }
        for name, budget in budgets.items():
            res = run_fvs_query(conn, e["vec"], k, budget, config.FETCH_BATCH_SIZE, e["tag"], ftags, True)
            ids = set(res["result_ids"])
            rows.append(dict(approach=name, pages=res["max_pages_read"],
                             recall=round(len(ids & gt) / max(len(gt), 1), 4), rows=len(ids)))

        best = min(pages["force_index"], pages["force_seqscan"], pages["force_prefilter"])
        for r in rows[-(len(PLAN_MODES) + len(budgets)):]:
            r.update(setting, tag=e["tag"], correlation=e["correlation"], best_pages=best,
                     regret_pages=max(r["pages"] - best, 0))
    return rows


def run_all():
    conn = psycopg2.connect(**config.DB_CONFIG)
    conn.autocommit = False
    all_rows = []

    # Group checks by the data they need, so each workload is generated once
    data_cfgs = {}
    for param, values in CHECKS:
        for v in values:
            cfg = {**DEFAULT, param: v}
            key = (cfg["seed"], cfg["overlap"], cfg["tag_freq"], cfg["rebuild"])
            data_cfgs.setdefault(key, []).append((param, v, cfg["k"]))

    t_start = time.time()
    for (seed, overlap, tag_freq, rebuild), runs in data_cfgs.items():
        print(f"\n  ▶ data: seed={seed}, overlap={overlap:g}, tag_freq={tag_freq:g}, "
              f"build #{rebuild}  "
              f"→ checks {[f'{p}={v}' for p, v, _ in runs]}")
        regenerate(seed, overlap, tag_freq)
        for k in sorted({k for _, _, k in runs}):
            t0 = time.time()
            setting = dict(seed=seed, overlap=overlap, tag_freq=tag_freq, k=k, rebuild=rebuild)
            rows = measure(conn, k, setting)
            all_rows.extend(rows)
            print(f"    measured K={k}: {len(rows)} runs ({time.time() - t0:.0f}s)")
    conn.close()

    print("\n  ▶ restoring the default workload")
    regenerate(DEFAULT["seed"], DEFAULT["overlap"], DEFAULT["tag_freq"])
    print(f"  ✓ Sensitivity runs done in {time.time() - t_start:.0f}s")

    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS / "sensitivity_runs.csv", index=False)
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def summarize(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["seed", "overlap", "tag_freq", "k", "rebuild", "correlation", "approach"]
    s = (df.groupby(keys)
           .agg(mean_pages=("pages", "mean"), recall=("recall", "mean"),
                rows=("rows", "mean"), mean_regret=("regret_pages", "mean"))
           .reset_index())
    s.to_csv(RESULTS / "sensitivity_summary.csv", index=False)
    return s


def check_rows(s: pd.DataFrame, param: str, values, corr: str = "negative") -> pd.DataFrame:
    """Rows of the summary for one check (the other parameters at DEFAULT)."""
    out = []
    for v in values:
        cfg = {**DEFAULT, param: v}
        m = ((s["seed"] == cfg["seed"]) & np.isclose(s["overlap"], cfg["overlap"])
             & np.isclose(s["tag_freq"], cfg["tag_freq"]) & (s["k"] == cfg["k"])
             & (s["rebuild"] == cfg["rebuild"])
             & (s["correlation"] == corr))
        out.append(s[m].assign(value=v))
    return pd.concat(out)


SERIES = [   # approach, label, color (same slots as run_benchmark.py)
    ("planner",              "Stock PostgreSQL",                     "#257de0"),
    ("pgv_cap2000",          "PostgreSQL + pgvector 2K cap",         "#f2a600"),
    ("fvs:planner_estimate", "Engine, PostgreSQL-estimated budget",  "#00b894"),
    ("fvs:oracle_budget",    "Engine, perfect budget (bound)",       "#6a4ce2"),
    ("fvs:oracle_route",     "Engine, perfect routing (bound)",      "#ec4647"),
]


def fmt_value(param, v):
    if param in ("tag_freq", "overlap"):
        return f"{v * 100:g}%"
    return str(v)


def plot(s: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#cccccc", "axes.grid": True,
                         "grid.color": "#e6e6e6", "axes.axisbelow": True,
                         "legend.frameon": False})
    fig, axes = plt.subplots(2, len(CHECKS), figsize=(3.3 * len(CHECKS), 6.2),
                             sharey="row", gridspec_kw={"height_ratios": [3, 2]})
    for j, (param, values) in enumerate(CHECKS):
        c = check_rows(s, param, values)
        x = np.arange(len(values))
        for approach, lab, color in SERIES:
            d = c[c["approach"] == approach].set_index("value").reindex(values)
            for i, col in enumerate(["mean_pages", "recall"]):
                axes[i][j].plot(x, d[col].values, marker="o", color=color, linewidth=2,
                                markersize=5, label=lab)
        for i in range(2):
            axes[i][j].set_xticks(x)
            axes[i][j].set_xticklabels([fmt_value(param, v) for v in values])
            axes[i][j].grid(axis="x", visible=False)
            default = DEFAULT[param]
            if default in values:
                axes[i][j].axvline(values.index(default), color="#999999", linewidth=0.8,
                                   linestyle=":", zorder=0)
        axes[0][j].set_title(PARAM_LABEL[param], fontsize=9.5)
        axes[1][j].set_xlabel("(dotted = default)", fontsize=8, color="#666666")
    axes[0][0].set_yscale("log")
    axes[0][0].set_ylabel("Mean 8KB pages per query (log)")
    axes[1][0].set_ylabel(f"Mean recall")
    axes[1][0].set_ylim(-0.05, 1.08)
    fig.suptitle("Sensitivity: two-tag filters, negative correlation (one setting varied at a time)",
                 fontsize=10.5, y=1.0)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
    fig.tight_layout()
    out = RESULTS / "plots" / "fig7_sensitivity.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {out.relative_to(ROOT)}")


def print_tables(s: pd.DataFrame):
    from tabulate import tabulate
    keys = [a for a, _, _ in SERIES]
    for param, values in CHECKS:
        c = check_rows(s, param, values)
        pages = c.pivot_table(index="value", columns="approach", values="mean_pages")[keys]
        rec = c.pivot_table(index="value", columns="approach", values="recall")[keys]
        t = pd.DataFrame(index=pages.index)
        for a, lab, _ in SERIES:
            t[lab] = [f"{p:,.0f} ({r:.2f})" for p, r in zip(pages[a], rec[a])]
        t.index = [fmt_value(param, v) for v in t.index]
        print(f"\n  {PARAM_LABEL[param]} — two-tag negative, mean pages (recall)")
        print(tabulate(t, headers="keys", tablefmt="github", disable_numparse=True))


def main():
    p = argparse.ArgumentParser(description="Sensitivity checks for the two-tag workload")
    p.add_argument("--plots-only", action="store_true",
                   help="Re-analyse results/sensitivity_runs.csv without rerunning")
    a = p.parse_args()
    df = pd.read_csv(RESULTS / "sensitivity_runs.csv") if a.plots_only else run_all()
    s = summarize(df)
    plot(s)
    print_tables(s)


if __name__ == "__main__":
    main()
