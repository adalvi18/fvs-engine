

import argparse
import sys
import os
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import seaborn as sns
except ImportError:
    sys.exit("❌  pip install pandas numpy matplotlib seaborn")

try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT STYLE
# ─────────────────────────────────────────────────────────────────────────────

PALETTE = {
    "normal":        "#4C72B0",   # Blue
    "force_index":   "#DD8452",   # Orange
    "force_seqscan": "#55A868",   # Green
    "fvs":           "#C44E52",   # Red
}

MODE_LABELS = {
    "normal":        "Oracle (Free Choice)",
    "force_index":   "Oracle (Force HNSW Index)",
    "force_seqscan": "Oracle (Force Seq Scan)",
    "fvs":           "FVS Engine",
}

sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)
plt.rcParams.update({
    "figure.dpi":    150,
    "savefig.dpi":   300,
    "savefig.bbox":  "tight",
    "font.family":   "DejaVu Sans",
})

PLOT_DIR = Path(__file__).parent.parent / config.BENCH_PLOT_DIR


def save_fig(fig, name: str):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_oracle_data() -> pd.DataFrame:
    path = Path(__file__).parent.parent / config.ORACLE_RESULTS_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Oracle CSV not found at {path}.\n"
            f"Run: python phase1_oracle/oracle_baseline.py first."
        )
    df = pd.read_csv(path)
    print(f"  ✓ Loaded oracle data: {len(df)} rows from {path.name}")
    return df


def load_fvs_data() -> pd.DataFrame:
    path = Path(__file__).parent.parent / "results" / "phase3_fvs_engine.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"FVS results not found at {path}.\n"
            f"Run: python phase3_bailout/fvs_engine.py first."
        )
    df = pd.read_csv(path)
    df["mode"] = "fvs"
    # Rename columns to match oracle schema
    df = df.rename(columns={
        "max_pages_read": "pages_read",
        "recall_at_k":    "recall_at_k",
    })
    print(f"  ✓ Loaded FVS data: {len(df)} rows from {path.name}")
    return df


def merge_datasets(oracle_df: pd.DataFrame, fvs_df: pd.DataFrame) -> pd.DataFrame:
    """Combine oracle and FVS data into one unified DataFrame."""
    shared_cols = ["query_id", "mode", "latency_ms", "pages_read", "recall_at_k"]
    oracle_subset = oracle_df[shared_cols].copy()
    fvs_subset    = fvs_df[["query_id", "mode", "latency_ms", "pages_read", "recall_at_k"]].copy()
    combined = pd.concat([oracle_subset, fvs_subset], ignore_index=True)
    return combined


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 1: Latency CDF
# ─────────────────────────────────────────────────────────────────────────────

def plot_latency_cdf(df: pd.DataFrame):
    """CDF of query latency across all modes."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for mode, grp in df.groupby("mode"):
        lat = grp["latency_ms"].sort_values()
        cdf = np.arange(1, len(lat) + 1) / len(lat)
        ax.plot(lat, cdf,
                label=MODE_LABELS.get(mode, mode),
                color=PALETTE.get(mode, "gray"),
                linewidth=2.2)

    ax.set_xlabel("Query Latency (ms)")
    ax.set_ylabel("CDF")
    ax.set_title("Query Latency CDF — Oracle vs FVS Engine")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    save_fig(fig, "fig1_latency_cdf.png")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 2: Pages Read Box Plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_pages_boxplot(df: pd.DataFrame):
    """Box plot of 8KB page reads per mode."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ordered_modes = ["normal", "force_index", "force_seqscan", "fvs"]
    present = [m for m in ordered_modes if m in df["mode"].unique()]
    labels  = [MODE_LABELS.get(m, m) for m in present]
    data    = [df[df["mode"] == m]["pages_read"].dropna().values for m in present]
    colors  = [PALETTE.get(m, "gray") for m in present]

    bp = ax.boxplot(data, patch_artist=True, notch=False, showfliers=True,
                    medianprops=dict(color="white", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("8KB Pages Read")
    ax.set_title("Physical I/O Distribution — Oracle vs FVS Engine")
    ax.set_yscale("symlog")  # symlog handles zero gracefully
    save_fig(fig, "fig2_pages_boxplot.png")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 3: Recall@K Bar Chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_recall_bar(df: pd.DataFrame):
    """Average Recall@K per mode."""
    fig, ax = plt.subplots(figsize=(7, 4))

    summary = df.groupby("mode")["recall_at_k"].agg(["mean", "sem"]).reset_index()
    ordered = ["normal", "force_index", "force_seqscan", "fvs"]
    summary["_order"] = summary["mode"].map({m: i for i, m in enumerate(ordered)})
    summary = summary.sort_values("_order")

    bars = ax.bar(
        range(len(summary)),
        summary["mean"],
        yerr=summary["sem"],
        capsize=5,
        color=[PALETTE.get(m, "gray") for m in summary["mode"]],
        alpha=0.85,
        error_kw=dict(elinewidth=1.5),
    )
    ax.set_xticks(range(len(summary)))
    ax.set_xticklabels(
        [MODE_LABELS.get(m, m) for m in summary["mode"]],
        rotation=15, ha="right"
    )
    ax.set_ylabel(f"Recall@{config.DEFAULT_K}")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Mean Recall@{config.DEFAULT_K} — Oracle vs FVS Engine")

    for bar, (_, row) in zip(bars, summary.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{row['mean']:.3f}",
                ha="center", va="bottom", fontsize=10)

    save_fig(fig, "fig3_recall_bar.png")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 4: Planner Regret Chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_planner_regret(df: pd.DataFrame):
    """
    Planner Regret = how much worse force_index is vs FVS engine.
    Shows delta latency and delta pages as paired bar charts.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Planner Regret: HNSW Index vs FVS Engine", fontsize=14)

    agg = df.groupby("mode")[["latency_ms", "pages_read"]].mean()

    baseline = "force_index"
    compare  = "fvs"

    if baseline not in agg.index or compare not in agg.index:
        print(f"  ⚠  Skipping Planner Regret plot: missing modes in data.")
        plt.close(fig)
        return

    modes_to_show = [m for m in ["normal", "force_index", "force_seqscan", "fvs"]
                     if m in agg.index]
    labels = [MODE_LABELS.get(m, m) for m in modes_to_show]
    colors = [PALETTE.get(m, "gray") for m in modes_to_show]

    # Subplot 1: Avg Latency
    ax = axes[0]
    vals = [agg.loc[m, "latency_ms"] for m in modes_to_show]
    ax.bar(range(len(modes_to_show)), vals, color=colors, alpha=0.85)
    ax.set_xticks(range(len(modes_to_show)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Avg Latency (ms)")
    ax.set_title("Latency by Mode")

    # Annotate FVS bar with savings arrow
    if compare in modes_to_show and baseline in modes_to_show:
        fvs_idx = modes_to_show.index(compare)
        idx_idx = modes_to_show.index(baseline)
        savings = agg.loc[baseline, "latency_ms"] - agg.loc[compare, "latency_ms"]
        ax.annotate(
            f"−{savings:.1f} ms\n(regret saved)",
            xy=(fvs_idx, agg.loc[compare, "latency_ms"]),
            xytext=(fvs_idx + 0.3, agg.loc[compare, "latency_ms"] * 1.3),
            arrowprops=dict(arrowstyle="->", color="darkred"),
            fontsize=9, color="darkred"
        )

    # Subplot 2: Avg Pages Read
    ax = axes[1]
    vals = [agg.loc[m, "pages_read"] for m in modes_to_show]
    ax.bar(range(len(modes_to_show)), vals, color=colors, alpha=0.85)
    ax.set_xticks(range(len(modes_to_show)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Avg 8KB Pages Read")
    ax.set_title("Physical I/O by Mode")

    save_fig(fig, "fig4_planner_regret.png")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 5: Bailout Timeline
# ─────────────────────────────────────────────────────────────────────────────

def plot_bailout_timeline(fvs_df: pd.DataFrame):
    """
    Per-query scatter plot: pages_read with bailout events highlighted.
    Shows that the FVS engine successfully caps I/O.
    """
    if "bailed_out" not in fvs_df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 4))

    bailed     = fvs_df[fvs_df["bailed_out"] == True]
    not_bailed = fvs_df[fvs_df["bailed_out"] == False]
    col_key    = "max_pages_read" if "max_pages_read" in fvs_df.columns else "pages_read"

    ax.scatter(not_bailed["query_id"], not_bailed[col_key],
               color=PALETTE["fvs"], alpha=0.5, s=20, label="FVS (no bailout)")
    ax.scatter(bailed["query_id"], bailed[col_key],
               color="orange", alpha=0.9, s=40, marker="X", label="FVS (bailed out)")

    if "budget_pages" in fvs_df.columns:
        avg_budget = fvs_df["budget_pages"].mean()
        ax.axhline(avg_budget, color="gray", linestyle="--",
                   linewidth=1.5, label=f"Avg Budget ({avg_budget:.0f} pages)")

    ax.set_xlabel("Query ID")
    ax.set_ylabel("8KB Pages Read")
    ax.set_title("FVS Engine — Per-Query I/O with Bailout Events")
    ax.legend(loc="upper right")
    save_fig(fig, "fig5_bailout_timeline.png")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 6: Pages vs Latency Scatter
# ─────────────────────────────────────────────────────────────────────────────

def plot_io_latency_scatter(df: pd.DataFrame):
    """Scatter of pages_read vs latency_ms to show I/O-latency correlation."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for mode, grp in df.groupby("mode"):
        ax.scatter(
            grp["pages_read"], grp["latency_ms"],
            label=MODE_LABELS.get(mode, mode),
            color=PALETTE.get(mode, "gray"),
            alpha=0.5, s=20,
        )

    ax.set_xlabel("8KB Pages Read")
    ax.set_ylabel("Query Latency (ms)")
    ax.set_title("I/O vs Latency Correlation")
    ax.legend(loc="upper left", markerscale=2)
    save_fig(fig, "fig6_io_latency_scatter.png")


# ─────────────────────────────────────────────────────────────────────────────
#  SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_table(df: pd.DataFrame):
    summary = df.groupby("mode").agg(
        n             = ("query_id",    "count"),
        avg_latency   = ("latency_ms",  "mean"),
        p50_latency   = ("latency_ms",  lambda x: x.quantile(0.50)),
        p95_latency   = ("latency_ms",  lambda x: x.quantile(0.95)),
        avg_pages     = ("pages_read",  "mean"),
        p95_pages     = ("pages_read",  lambda x: x.quantile(0.95)),
        avg_recall    = ("recall_at_k", "mean"),
    ).round(2)

    ordered = ["normal", "force_index", "force_seqscan", "fvs"]
    summary = summary.reindex([m for m in ordered if m in summary.index])
    summary.index = [MODE_LABELS.get(m, m) for m in summary.index]

    print(f"\n{'='*80}")
    print(f"  PHASE 4 — End-to-End Benchmark Summary")
    print(f"{'='*80}")
    try:
        from tabulate import tabulate
        print(tabulate(summary, headers="keys", tablefmt="github", floatfmt=".2f"))
    except ImportError:
        print(summary.to_string())

    # Planner Regret
    agg = df.groupby("mode")[["latency_ms", "pages_read"]].mean()
    if "force_index" in agg.index and "fvs" in agg.index:
        lat_regret   = agg.loc["force_index", "latency_ms"]  - agg.loc["fvs", "latency_ms"]
        page_regret  = agg.loc["force_index", "pages_read"]  - agg.loc["fvs", "pages_read"]
        print(f"\n  ★ PLANNER REGRET (force_index vs FVS engine):")
        print(f"    Latency saved : {lat_regret:+.1f} ms")
        print(f"    Pages saved   : {page_regret:+.1f} pages")
        if lat_regret > 0:
            print(f"    → FVS engine is {lat_regret:.1f} ms FASTER than raw HNSW.")
        else:
            print(f"    → FVS engine is {-lat_regret:.1f} ms SLOWER (investigate bailout cost).")
    print()


# ─────────────────────────────────────────────────────────────────────────────
#  ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

def run_full_benchmark(num_queries: int, k: int, budget_model: str, batch: int):
    """Run Phase 1 oracle + Phase 3 FVS engine back-to-back."""
    print(f"\n  Running Phase 1 Oracle (n={num_queries})...")
    from phase1_oracle.oracle_baseline import run_oracle_baseline
    run_oracle_baseline(
        num_queries=num_queries,
        k=k,
        output_csv=config.ORACLE_RESULTS_CSV,
        inject_nc=False,
    )

    print(f"\n  Running Phase 3 FVS Engine (n={num_queries})...")
    from phase3_bailout.fvs_engine import BudgetEstimator, run_fvs_engine
    estimator = BudgetEstimator(model_path=budget_model)
    run_fvs_engine(
        num_queries=num_queries,
        k=k,
        batch_size=batch,
        budget_estimator=estimator,
        compute_recall=True,
    )


def run_plots():
    """Load existing CSVs and regenerate all plots."""
    print(f"\n  Loading benchmark data...")
    oracle_df = load_oracle_data()
    fvs_df    = load_fvs_data()
    combined  = merge_datasets(oracle_df, fvs_df)

    print(f"\n  Generating plots in {PLOT_DIR}...")
    plot_latency_cdf(combined)
    plot_pages_boxplot(combined)
    plot_recall_bar(combined)
    plot_planner_regret(combined)
    plot_bailout_timeline(fvs_df)
    plot_io_latency_scatter(combined)
    print_summary_table(combined)


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FVS Engine Phase 4 — End-to-End Benchmark"
    )
    parser.add_argument("--full",         action="store_true",
                        help="Run oracle + FVS engine from scratch")
    parser.add_argument("--plots-only",   action="store_true",
                        help="Only regenerate plots from existing CSVs")
    parser.add_argument("--queries",      type=int, default=config.BENCH_NUM_QUERIES)
    parser.add_argument("--k",            type=int, default=config.DEFAULT_K)
    parser.add_argument("--batch",        type=int, default=config.FETCH_BATCH_SIZE)
    parser.add_argument("--budget-model", type=str, default=None)
    args = parser.parse_args()

    if args.full:
        run_full_benchmark(args.queries, args.k, args.budget_model, args.batch)
        run_plots()
    elif args.plots_only:
        run_plots()
    else:
        # Default: plots only if data exists, otherwise print help
        try:
            run_plots()
        except FileNotFoundError as e:
            print(f"\n  ❌  {e}")
            print(f"  → Run with --full to execute all phases first.\n")
            parser.print_help()


if __name__ == "__main__":
    main()

