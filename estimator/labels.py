"""Training labels from the Oracle traces.

For each query, the label is read at the FIRST batch where the HNSW cursor had reached the
recall target:
    label_pages  pages accessed up to that batch   (target of the cost head)
    label_rows   rows fetched up to that batch     (target of the recall head / fetch cap)
    reached      False if the target was never reached; the label is then the value at the
                 last batch (a lower bound). Such queries are exactly the ones that should
                 bail out, check how many there are per setting before trusting the models.

Run:  python -m estimator.labels   -> data/artifacts/labels.parquet
"""
import pandas as pd

from common import artifacts_dir, load_config


def make_labels(traces, recall_target):
    traces = traces.sort_values(["qid", "batch_no"])
    last = traces.groupby("qid").tail(1)[["qid", "pages", "rows_fetched"]]
    hit = (traces[traces["recall"] >= recall_target]
           .groupby("qid").head(1)[["qid", "pages", "rows_fetched"]])
    out = last.merge(hit, on="qid", how="left", suffixes=("_last", "_hit"))
    out["reached"] = out["pages_hit"].notna()
    out["label_pages"] = out["pages_hit"].fillna(out["pages_last"])
    out["label_rows"] = out["rows_fetched_hit"].fillna(out["rows_fetched_last"])
    return out[["qid", "reached", "label_pages", "label_rows"]]


def main():
    cfg = load_config()
    art = artifacts_dir(cfg)
    traces = pd.read_parquet(art / "traces.parquet")
    labels = make_labels(traces, cfg["workload"]["recall_target"])
    labels.to_parquet(art / "labels.parquet", index=False)

    queries = pd.read_parquet(art / "queries.parquet")
    summary = labels.merge(queries, on="qid").groupby(["selectivity", "correlation"]).agg(
        n=("qid", "size"), reached=("reached", "mean"),
        median_pages=("label_pages", "median"), median_rows=("label_rows", "median"))
    print(summary.round(2).to_string())
    print(f"wrote labels.parquet ({len(labels)} rows)")


if __name__ == "__main__":
    main()
