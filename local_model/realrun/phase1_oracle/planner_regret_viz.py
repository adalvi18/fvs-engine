"""
Phase 1 — Planner Regret Visualizer
=====================================
Standalone script to generate the "Planner Regret" heatmap and
per-query breakdown plots from the oracle baseline CSV.

This supplements the Phase 4 mega-benchmark with a focused deep-dive
on WHY the HNSW index fails (which queries, what patterns).

Usage
─────
  python phase1_oracle/planner_regret_viz.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    sys.exit("❌  pip install pandas numpy matplotlib seaborn")

PLOT_DIR = Path(__file__).parent.parent / "results" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)


def load_data() -> pd.DataFrame:
    csv_path = Path(__file__).parent.parent / config.ORACLE_RESULTS_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"No oracle baseline CSV at {csv_path}.\n"
            "Run oracle_baseline.py first."
        )
    return pd.read_csv(csv_path)


def plot_regret_per_query(df: pd.DataFrame):
    """
    For each query, compute regret = latency_force_index - latency_force_seqscan.
    Positive regret means HNSW was slower than seqscan for that query.
    """
    pivot = df.pivot_table(
        index="query_id",
        columns="mode",
        values="latency_ms",
        aggfunc="mean"
    )
    if "force_index" not in pivot.columns or "force_seqscan" not in pivot.columns:
        print("  ⚠  Missing modes in data. Skipping regret per-query plot.")
        return

    pivot["regret_ms"] = pivot["force_index"] - pivot["force_seqscan"]
    pivot = pivot.sort_values("regret_ms", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#C44E52" if r > 0 else "#55A868" for r in pivot["regret_ms"]]
    ax.bar(range(len(pivot)), pivot["regret_ms"], color=colors, alpha=0.8)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_xlabel("Query (sorted by regret)")
    ax.set_ylabel("Planner Regret (ms)\nindex − seqscan")
    ax.set_title("Per-Query Planner Regret\n(Red = HNSW worse than SeqScan)")

    out = PLOT_DIR / "fig0_planner_regret_per_query.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {out}")

    # Stats
    n_positive = (pivot["regret_ms"] > 0).sum()
    pct = n_positive / len(pivot) * 100
    print(f"  → {n_positive}/{len(pivot)} queries ({pct:.1f}%) have POSITIVE regret")
    print(f"     (HNSW index was SLOWER than sequential scan for those queries)")
    print(f"  → Max regret : {pivot['regret_ms'].max():.1f} ms")
    print(f"  → Avg regret : {pivot['regret_ms'].mean():.1f} ms")


def plot_io_vs_latency_by_mode(df: pd.DataFrame):
    """Pages read vs latency scatter, faceted by planner mode."""
    g = sns.FacetGrid(df, col="mode", col_wrap=3, height=3.5, sharey=False, sharex=False)
    g.map_dataframe(sns.scatterplot, x="pages_read", y="latency_ms", alpha=0.5, s=20)
    g.set_axis_labels("8KB Pages Read", "Latency (ms)")
    g.set_titles(col_template="{col_name}")
    g.figure.suptitle("I/O vs Latency by Planner Mode", y=1.02)

    out = PLOT_DIR / "fig0b_io_latency_facet.png"
    g.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {out}")


def main():
    print(f"\n  FVS ENGINE — Planner Regret Visualizer")
    df = load_data()
    plot_regret_per_query(df)
    plot_io_vs_latency_by_mode(df)
    print(f"\n  Done. Plots in {PLOT_DIR}\n")


if __name__ == "__main__":
    main()

