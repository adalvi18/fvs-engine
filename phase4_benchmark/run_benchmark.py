"""
Phase 4 — End-to-End Benchmark + Paper Figures
===============================================
Compares every Phase 3 engine variant against the Phase 1 baselines, with
STOCK POSTGRESQL (the planner's own choice, mode "normal") as the reference.
Forcing the HNSW index is a strawman: the planner already avoids it when it
can tell a filter is selective. The question the paper has to answer is
"when does the engine beat what PostgreSQL does on its own?"

Inputs
  results/phase1_oracle_baseline.csv   (one row per workload tag x planner mode)
  results/phase3_<variant>.csv         (one file per engine variant; all are loaded)

Approaches
  planner        stock PostgreSQL (mode "normal")                   <- reference
  pgv_*          stock PostgreSQL + one pgvector knob (scan cap / relaxed order)
  force_index    HNSW index forced
  best_exact     cheaper of force_seqscan / force_prefilter per query
  fvs:<variant>  engine runs. Variants named oracle_* are UPPER BOUNDS
                 (budgets taken from the measured Phase 1 costs), not
                 learned results.

Outputs
  results/phase4_summary.csv           per approach: totals, latency, recall, vs planner
  results/phase4_by_cell.csv           per approach x (kind, selectivity, correlation)
  results/plots/fig1_pages_by_cell.png
  results/plots/fig2_totals_vs_planner.png
  results/plots/fig3_guard_ablation.png
  results/plots/fig4_latency_cdf.png
  results/plots/fig5_recall.png
  results/plots/fig6_tradeoff_hard_cell.png

Usage
  python phase4_benchmark/run_benchmark.py --plots-only
  python phase4_benchmark/run_benchmark.py --full --queries 450
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

try:
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("❌  pip install pandas numpy matplotlib")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PLOT_DIR = ROOT / config.BENCH_PLOT_DIR

# ─────────────────────────────────────────────────────────────────────────────
#  STYLE
#  Categorical slots in fixed order, one per approach (never cycled).
#  Ablation runs (guard off) are drawn in neutral gray next to their parent.
# ─────────────────────────────────────────────────────────────────────────────

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9c9c9c"
TEXT = "#333333"

# Main approaches, in plotting order. Variants not listed here still appear in
# the tables; only these are drawn in the main figures.
MAIN = [
    ("planner",              "Stock PostgreSQL (planner)"),
    ("force_index",          "HNSW index forced"),
    ("best_exact",           "Best exact plan"),
    ("pgv_cap2000",          "PostgreSQL + pgvector 2K-tuple cap"),
    ("fvs:fixed3000",        "Engine, fixed 3K budget"),
    ("fvs:planner_estimate", "Engine, PostgreSQL-estimated budget"),
    ("fvs:oracle_budget",    "Engine, perfect budget (bound)"),
    ("fvs:oracle_route",     "Engine, perfect routing (bound)"),
]
COLOR = {key: SLOTS[i] for i, (key, _) in enumerate(MAIN)}
LABEL = dict(MAIN)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})


def label(key: str) -> str:
    if key in LABEL:
        return LABEL[key]
    if key.endswith("_noguard"):
        return label(key[:-8]).replace(" (bound)", "") + ", no in-scan guard"
    if key.startswith("fvs:"):
        return "Engine, " + key[4:].replace("_", " ")
    if key.startswith("pgv_cap"):
        n = int(key[len("pgv_cap"):])
        return f"PostgreSQL + pgvector {n // 1000}K-tuple cap"
    return {"force_seqscan": "Seq scan forced", "force_prefilter": "Pre-filter forced",
            "pgv_relaxed": "PostgreSQL + pgvector relaxed order"}.get(key, key)


def save_fig(fig, name: str):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: {path.relative_to(ROOT)}")


# ─────────────────────────────────────────────────────────────────────────────
#  DATA
# ─────────────────────────────────────────────────────────────────────────────

LATENCY_SOURCE = ""

CELL = ["kind", "selectivity", "correlation"]
COLS = ["tag", "approach"] + CELL + ["latency_ms", "pages_read", "recall_at_k"]
# (+ best_plan_pages, regret_pages added in load_all)


def load_all() -> pd.DataFrame:
    """One row per (query tag, approach)."""
    oracle_path = ROOT / config.ORACLE_RESULTS_CSV
    if not oracle_path.exists():
        raise FileNotFoundError(f"{oracle_path} missing. Run phase1_oracle/oracle_baseline.py.")
    o = pd.read_csv(oracle_path)
    o = o[o["tag"].notna()].copy()
    o["approach"] = o["mode"].replace({"normal": "planner"})

    # best_exact: per query, whichever exact non-index plan read fewer pages
    exact = o[o["mode"].isin(["force_seqscan", "force_prefilter"])]
    best = exact.loc[exact.groupby("tag")["pages_read"].idxmin()].copy()
    best["approach"] = "best_exact"

    frames = [o[COLS], best[COLS]]
    files = sorted(RESULTS.glob("phase3_*.csv"))
    if not files:
        raise FileNotFoundError("No results/phase3_*.csv. Run phase3_bailout/fvs_engine.py.")
    for f in files:
        d = pd.read_csv(f)
        if "tag" not in d or d["tag"].isna().all():
            print(f"  ⚠  Skipping {f.name}: not a filtered-workload run")
            continue
        variant = d["variant"].iloc[0] if "variant" in d else f.stem.replace("phase3_", "")
        d = d.rename(columns={"max_pages_read": "pages_read"})
        d["approach"] = f"fvs:{variant}"
        frames.append(d[COLS])
        print(f"  ✓ Loaded {f.name}: {len(d)} queries")
    df = pd.concat(frames, ignore_index=True)

    # Latency: use the timing harness (same conditions for every approach) when
    # it has run. Phase 1/3 latencies are single runs taken in different
    # passes with different cache states, so they aren't comparable.
    global LATENCY_SOURCE
    runs_path = RESULTS / "timing_runs.csv"
    if runs_path.exists():
        from phase4_benchmark.timing_harness import per_query
        runs = pd.read_csv(runs_path)
        t = per_query(runs)[["tag", "approach", "latency_ms"]].rename(columns={"latency_ms": "timed"})
        df = df.merge(t, on=["tag", "approach"], how="left")
        df["latency_ms"] = df["timed"]
        df = df.drop(columns="timed")
        LATENCY_SOURCE = (f"warm cache, median of {runs['rep'].nunique()} interleaved runs "
                          f"(timing_harness.py)")
        missing = sorted(df.loc[df["latency_ms"].isna(), "approach"].unique())
        if missing:
            print(f"  ⚠  No harness timings for {missing}; their latency is left blank")
    else:
        LATENCY_SOURCE = "single run per query (Phase 1/3) — NOT comparable; run timing_harness.py"
        print(f"  ⚠  results/timing_runs.csv missing: latencies are {LATENCY_SOURCE}")
    print(f"  → Latency source: {LATENCY_SOURCE}")

    # Per-query best plan (cheapest of forced index / seqscan / pre-filter):
    # every approach's "regret" = its pages minus this.
    plans = o[o["mode"].isin(["force_index", "force_seqscan", "force_prefilter"])]
    best_pages = plans.groupby("tag")["pages_read"].min().rename("best_plan_pages")
    df = df.merge(best_pages, on="tag", how="left")
    df["regret_pages"] = (df["pages_read"] - df["best_plan_pages"]).clip(lower=0)

    # Compare only queries that every approach ran
    n_approaches = df["approach"].nunique()
    full = df.groupby("tag")["approach"].nunique()
    keep = full[full == n_approaches].index
    dropped = df["tag"].nunique() - len(keep)
    if dropped:
        print(f"  ⚠  {dropped} tags missing from some approach; comparing {len(keep)} common tags")
    return df[df["tag"].isin(keep)].copy()


def cell_label(c, sep="\n") -> str:
    kind, sel, corr = c
    head = "2-tag " if kind == "conjunction" else ""
    return f"{head}{sel*100:g}%{sep}{corr}"


def cell_order(df):
    kinds = [k for k in ["single", "conjunction"] if k in set(df["kind"])]
    corrs = [c for c in ["negative", "none", "positive"] if c in set(df["correlation"])]
    return [(k, s, c) for k in kinds
            for s in sorted(df.loc[df["kind"] == k, "selectivity"].unique())
            for c in corrs]
    return [(s, c) for s in sels for c in corrs]


# ─────────────────────────────────────────────────────────────────────────────
#  TABLES
# ─────────────────────────────────────────────────────────────────────────────

def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = df.groupby("approach").agg(
        queries=("tag", "count"),
        total_pages=("pages_read", "sum"),
        mean_pages=("pages_read", "mean"),
        p95_pages=("pages_read", lambda x: x.quantile(0.95)),
        mean_latency_ms=("latency_ms", "mean"),
        p95_latency_ms=("latency_ms", lambda x: x.quantile(0.95)),
        recall=("recall_at_k", "mean"),
        regret_pages=("regret_pages", "sum"),
        mean_regret_pages=("regret_pages", "mean"),
    )
    ref = s.loc["planner"]
    s["regret_vs_planner_%"] = (s["regret_pages"] / ref["regret_pages"] - 1) * 100
    s["pages_vs_planner_%"] = (s["total_pages"] / ref["total_pages"] - 1) * 100
    s["latency_vs_planner_%"] = (s["mean_latency_ms"] / ref["mean_latency_ms"] - 1) * 100
    s = s.sort_values("total_pages")
    s.index = [label(k) for k in s.index]

    c = (df.groupby(["approach"] + CELL)
           .agg(mean_pages=("pages_read", "mean"), mean_latency_ms=("latency_ms", "mean"),
                recall=("recall_at_k", "mean"), mean_regret_pages=("regret_pages", "mean"))
           .reset_index())
    return s.round(2), c.round(3)


def print_tables(summary, by_cell, df):
    try:
        from tabulate import tabulate
        fmt = lambda t, raw=False: tabulate(t, headers="keys", tablefmt="github",
                                            floatfmt=",.0f", disable_numparse=raw)
    except ImportError:
        fmt = lambda t, raw=False: t.to_string()

    print(f"\n{'='*90}\n  PHASE 4 — all approaches vs stock PostgreSQL (planner)\n{'='*90}")
    t = pd.DataFrame({
        "total pages":      summary["total_pages"].map("{:,.0f}".format),
        "regret pages":     summary["regret_pages"].map("{:,.0f}".format),
        "pages vs planner": summary["pages_vs_planner_%"].map("{:+.1f}%".format),
        "mean ms":          summary["mean_latency_ms"].map("{:.2f}".format),
        "ms vs planner":    summary["latency_vs_planner_%"].map("{:+.1f}%".format),
        "p95 ms":           summary["p95_latency_ms"].map("{:.2f}".format),
        "recall":           summary["recall"].map("{:.3f}".format),
    }, index=summary.index)
    print(fmt(t, raw=True))

    keys = [k for k, _ in MAIN if k in set(df["approach"])]
    piv = (by_cell[by_cell["approach"].isin(keys)]
           .pivot_table(index=CELL, columns="approach", values="mean_pages")
           [keys].reindex(cell_order(df)))
    piv.index = [cell_label(c, " ") for c in piv.index]
    piv.columns = [label(k) for k in piv.columns]
    rp = (by_cell[by_cell["approach"].isin(keys)]
          .pivot_table(index=CELL, columns="approach", values="mean_regret_pages")
          [keys].reindex(cell_order(df)))
    rp.index = [cell_label(c, " ") for c in rp.index]
    rp.columns = [label(k) for k in rp.columns]
    print("\n  Regret vs the best plan, mean pages per query, by cell")
    print("  (pages read − cheapest of index / seqscan / pre-filter; the planner column is Planner Regret)")
    print(fmt(rp.round(0)))

    print(f"\n  Mean pages read per query, by cell")
    print(fmt(piv.round(0)))
    print(f"\n  Latency: {LATENCY_SOURCE}. Paired CIs: results/timing_summary.csv")
    print("\n  Engine variants named 'perfect …' / oracle_* are upper bounds (budgets taken from")
    print("  the measured Phase 1 costs), not learned results.\n")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURES
# ─────────────────────────────────────────────────────────────────────────────

def fig_pages_by_cell(df, by_cell):
    """Mean pages per query, each cell, main approaches. Log scale: values span 600-80K."""
    keys = [k for k, _ in MAIN if k in set(df["approach"])]
    cells = cell_order(df)
    piv = by_cell.pivot_table(index=CELL, columns="approach",
                              values="mean_pages").reindex(cells)
    fig, ax = plt.subplots(figsize=(max(10, 1.05 * len(cells)), 4))
    n = len(keys)
    width = 0.8 / n
    x = np.arange(len(cells))
    for i, k in enumerate(keys):
        ax.bar(x - 0.4 + width * (i + 0.5), piv[k].values, width * 0.92,
               color=COLOR[k], label=label(k), linewidth=0)
    ax.set_yscale("log")
    ax.set_ylim(top=piv[keys].max().max() * 1.6)
    ax.set_ylabel("Mean 8KB pages read per query (log)")
    ax.set_xticks(x)
    ax.set_xticklabels([cell_label(c) for c in cells])
    n_single = sum(1 for c in cells if c[0] == "single")
    if 0 < n_single < len(cells):
        ax.axvline(n_single - 0.5, color=TEXT, linewidth=0.8, linestyle=":")
        ax.text(n_single - 0.45, ax.get_ylim()[1], " two-tag filters (planner misestimates)",
                fontsize=8, color=TEXT, va="top")
    ax.set_xlabel("Filter selectivity / correlation with the query")
    ax.grid(axis="x", visible=False)
    ax.set_title("Pages read per query, by workload cell")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8)
    save_fig(fig, "fig1_pages_by_cell.png")


def fig_totals(summary_raw):
    """Total pages and mean latency per approach, each its own chart (no dual axis).
    Full-scan plans (~15x the planner) are left to the table: drawn here they
    squash the differences that matter into a sliver."""
    s = summary_raw.drop(index=["best_exact", "force_seqscan", "force_prefilter"], errors="ignore")
    s = s[~s.index.str.endswith("_noguard")]   # ablations live in fig3
    s = s.sort_values("total_pages", ascending=False)
    colors = [COLOR.get(k, NEUTRAL) for k in s.index]
    labels = [label(k) for k in s.index]
    y = np.arange(len(s))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(s) + 1.2), sharey=True)
    for ax, col, title, unit in [
        (axes[0], "total_pages", "Total pages read (all queries)", "pages"),
        (axes[1], "mean_latency_ms", "Mean latency per query (warm cache)", "ms"),
    ]:
        ax.barh(y, s[col].values, color=colors, height=0.7, linewidth=0)
        ref = s.loc["planner", col]
        ax.axvline(ref, color=TEXT, linewidth=1, linestyle="--")
        ax.text(ref, len(s) - 0.4, " planner", color=TEXT, fontsize=8, va="bottom")
        for yi, v in zip(y, s[col].values):
            txt = f"{v/1e6:.2f}M" if col == "total_pages" else f"{v:.2f} {unit}"
            ax.text(v, yi, " " + txt, va="center", fontsize=7.5, color=TEXT)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, s[col].max() * 1.22)
        if col == "total_pages":
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e6:.1f}M"))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    save_fig(fig, "fig2_totals_vs_planner.png")


def fig_guard_ablation(df, by_cell):
    """In-scan guard on vs off, for each budget source that has both runs."""
    pairs = []
    for k in sorted(set(df["approach"])):
        if k.startswith("fvs:") and k.endswith("_noguard") and k[:-8] in set(df["approach"]):
            pairs.append((k[:-8], k))
    if not pairs:
        print("  ⚠  No guard on/off pairs; skipping fig3")
        return
    cells = [c for c in cell_order(df) if c[2] == "negative"]
    piv = by_cell.pivot_table(index=CELL, columns="approach",
                              values="mean_pages").reindex(cells)
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.5 * len(pairs), 3.6), sharey=True, squeeze=False)
    x = np.arange(len(cells))
    for ax, (on, off) in zip(axes[0], pairs):
        ax.bar(x - 0.2, piv[off].values, 0.38, color=NEUTRAL, label="Between-batch check only", linewidth=0)
        ax.bar(x + 0.2, piv[on].values, 0.38, color=COLOR.get(on, SLOTS[6]), label="+ in-scan guard", linewidth=0)
        ax.set_xticks(x)
        ax.set_xticklabels([cell_label(c) for c in cells], fontsize=8)
        ax.set_title(label(on).replace(" (bound)", " (bound)"))
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8, loc="upper left")
    axes[0][0].set_ylabel("Mean 8KB pages read per query")
    save_fig(fig, "fig3_guard_ablation.png")


def fig_latency_cdf(df):
    keys = [k for k, _ in MAIN if k in set(df["approach"])]
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in keys:
        v = np.sort(df.loc[df["approach"] == k, "latency_ms"].values)
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=COLOR[k], linewidth=2, label=label(k))
    ax.set_xscale("log")
    ax.set_xlabel("Query latency (ms, log)")
    ax.set_ylabel("Fraction of queries")
    ax.set_title("Latency distribution (warm cache, per-query median)")
    ax.legend(fontsize=8, loc="lower right")
    save_fig(fig, "fig4_latency_cdf.png")


def fig_recall(summary_raw):
    keys = [k for k, _ in MAIN if k in summary_raw.index]
    vals = summary_raw.loc[keys, "recall"].values
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(keys))
    ax.barh(y, vals, color=[COLOR[k] for k in keys], height=0.65, linewidth=0)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([label(k) for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(f"Mean recall@{config.DEFAULT_K} (vs exact filtered top-K)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Result quality")
    save_fig(fig, "fig5_recall.png")


def fig_tradeoff(df, by_cell):
    """
    Pages vs recall in the hard cell (two-tag, 1%, negative). pgvector's scan
    cap saves pages there by returning fewer than K rows; the table of totals
    alone would rank it first. This puts both axes on one view.
    """
    cell = ("conjunction", 0.01, "negative")
    sub = by_cell.set_index(CELL).sort_index()
    if cell not in sub.index:
        print("  ⚠  No two-tag negative cell; skipping fig6")
        return
    sub = sub.loc[[cell]].reset_index().set_index("approach")
    keep = [a for a in sub.index
            if not a.endswith("_noguard") and a not in ("force_seqscan", "force_prefilter")]
    sub = sub.loc[keep]
    # Merge points that coincide (same pages within 3% and same recall):
    # one marker, labels joined.
    pts = []
    for a, r in sub.sort_values("mean_pages").iterrows():
        for p in pts:
            if abs(r["recall"] - p["y"]) < 0.01 and abs(r["mean_pages"] / p["x"] - 1) < 0.03:
                p["names"].append(a)
                break
        else:
            pts.append({"x": r["mean_pages"], "y": r["recall"], "names": [a]})

    fig, ax = plt.subplots(figsize=(9, 5))
    # Points sharing a recall band: stack their labels downward (into the
    # empty area under the band) with leader lines, one row per point.
    from collections import Counter
    band_of = lambda y: round(y * 20)          # 0.05-wide recall bands
    crowd = Counter(band_of(p["y"]) for p in pts)
    seen = Counter()
    for p in pts:
        band = band_of(p["y"])
        i = seen[band]
        seen[band] += 1
        dy = -18 * (i + 1) if crowd[band] > 1 else 0
        color = COLOR.get(p["names"][0], NEUTRAL)
        ax.scatter(p["x"], p["y"], s=70, color=color, zorder=3, edgecolor="white", linewidth=1.5)
        text = " / ".join(label(n) for n in p["names"])
        ax.annotate(text, (p["x"], p["y"]), xytext=(8, dy), textcoords="offset points",
                    va="center", fontsize=7.5, color=TEXT,
                    arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.6) if dy else None)
    ax.set_xscale("log")
    ax.set_xlabel("Mean 8KB pages read per query (log)")
    ax.set_ylabel(f"Mean recall@{config.DEFAULT_K}")
    ax.set_ylim(-0.08, 1.15)
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)    # room for labels on the right
    ax.set_title("Two-tag 1% negative filters: I/O vs result quality "
                 "(better = further left and higher)", fontsize=9.5)
    save_fig(fig, "fig6_tradeoff_hard_cell.png")


# ─────────────────────────────────────────────────────────────────────────────
#  ORCHESTRATION
# ─────────────────────────────────────────────────────────────────────────────

PHASE3_RUNS = [
    dict(source="fixed", budget=config.DEFAULT_IO_BUDGET_PAGES, guard=True),
    dict(source="fixed", budget=config.DEFAULT_IO_BUDGET_PAGES, guard=False),
    dict(source="planner-estimate", guard=True),
    dict(source="oracle-budget", guard=True),
    dict(source="oracle-budget", guard=False),
    dict(source="oracle-route", guard=True),
]


def run_full_benchmark(num_queries: int, k: int, budget_model: str, batch: int):
    """Phase 1 oracle, then every Phase 3 variant (+ the model run if given)."""
    from phase1_oracle.oracle_baseline import run_oracle_baseline
    from phase3_bailout.fvs_engine import (BudgetEstimator, FixedBudgetEstimator,
                                           OracleBudgetEstimator, PlannerEstimateBudgetEstimator,
                                           run_fvs_engine)
    print(f"\n  Running Phase 1 oracle (n={num_queries})...")
    run_oracle_baseline(num_queries=num_queries, k=k,
                        output_csv=config.ORACLE_RESULTS_CSV, inject_nc=False)

    runs = list(PHASE3_RUNS)
    if budget_model:
        runs.append(dict(source="model", guard=True))
    for r in runs:
        if r["source"] == "fixed":
            est, name = FixedBudgetEstimator(r["budget"]), f"fixed{r['budget']}"
        elif r["source"] == "planner-estimate":
            est, name = PlannerEstimateBudgetEstimator(), "planner_estimate"
        elif r["source"] == "model":
            est, name = BudgetEstimator(model_path=budget_model), "model"
        else:
            kind = r["source"].split("-", 1)[1]
            est, name = OracleBudgetEstimator(kind), f"oracle_{kind}"
        name += "" if r["guard"] else "_noguard"
        run_fvs_engine(num_queries=num_queries, k=k, batch_size=batch, budget_estimator=est,
                       compute_recall=True, scan_guard=r["guard"], variant=name)


def run_plots():
    print("\n  Loading benchmark data...")
    df = load_all()
    summary, by_cell = summarize(df)

    # raw (un-relabelled) summary for figures
    raw = df.groupby("approach").agg(total_pages=("pages_read", "sum"),
                                     mean_latency_ms=("latency_ms", "mean"),
                                     recall=("recall_at_k", "mean"))

    summary.to_csv(RESULTS / "phase4_summary.csv", index_label="approach")
    by_cell.to_csv(RESULTS / "phase4_by_cell.csv", index=False)
    print(f"  ✓ Saved: results/phase4_summary.csv, results/phase4_by_cell.csv")

    print(f"\n  Generating plots in {PLOT_DIR.relative_to(ROOT)}/ ...")
    fig_pages_by_cell(df, by_cell)
    fig_totals(raw)
    fig_guard_ablation(df, by_cell)
    fig_latency_cdf(df)
    fig_recall(raw)
    fig_tradeoff(df, by_cell)
    print_tables(summary, by_cell, df)


def main():
    parser = argparse.ArgumentParser(description="FVS Engine Phase 4 — End-to-End Benchmark")
    parser.add_argument("--full", action="store_true",
                        help="Run the Phase 1 oracle + all Phase 3 variants, then plot")
    parser.add_argument("--plots-only", action="store_true",
                        help="Only regenerate tables and plots from existing CSVs")
    parser.add_argument("--queries", type=int, default=config.BENCH_NUM_QUERIES)
    parser.add_argument("--k", type=int, default=config.DEFAULT_K)
    parser.add_argument("--batch", type=int, default=config.FETCH_BATCH_SIZE)
    parser.add_argument("--budget-model", type=str, default=None,
                        help="Also run the engine with this budget model (.pkl)")
    args = parser.parse_args()

    if args.full:
        run_full_benchmark(args.queries, args.k, args.budget_model, args.batch)
    try:
        run_plots()
    except FileNotFoundError as e:
        print(f"\n  ❌  {e}\n  → Run with --full to execute all phases first.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
