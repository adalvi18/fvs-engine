"""Selectivity-to-system-tax phase map.

For each (selectivity, correlation) cell: the average pages accessed and recall of the
non-adaptive paths, from runs.parquet. The cells where pages jump (or recall drops) are the
region where the bailout is needed (RQ1).

Outputs: phase_map.csv and phase_map_<path>.png in data/artifacts/

Run:  python -m eval.phase_map
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import artifacts_dir, load_config


def heatmap(pivot, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    im = ax.imshow(pivot.values, cmap="Greys", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), [f"{c:.0%}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xlabel("selectivity (share of rows passing the filter)")
    ax.set_title(title, fontsize=10)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:,.0f}", ha="center", va="center", fontsize=9,
                    color="white" if v > pivot.values.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    cfg = load_config()
    art = artifacts_dir(cfg)
    runs = pd.read_parquet(art / "runs.parquet")
    queries = pd.read_parquet(art / "queries.parquet")
    data = runs.merge(queries[["qid", "selectivity", "correlation"]], on="qid")

    summary = data.groupby(["path", "correlation", "selectivity"]).agg(
        mean_pages=("pages", "mean"), mean_ms=("ms", "mean"), mean_recall=("recall", "mean"),
        n=("qid", "size")).reset_index()
    summary.to_csv(art / "phase_map.csv", index=False)

    for path, g in summary.groupby("path"):
        pivot = g.pivot(index="correlation", columns="selectivity", values="mean_pages")
        heatmap(pivot, f"{path}: mean pages accessed", art / f"phase_map_{path}.png")
    print(summary.round(2).to_string())
    print(f"wrote phase_map.csv and {summary['path'].nunique()} heatmaps to {art}")


if __name__ == "__main__":
    main()
