"""Regret, violation rate and cost tables on the TEST split.

Oracle for a query = the fastest non-adaptive path that reaches the recall target.
Regret = a method's latency minus the Oracle latency for the same query.

Inputs:  runs.parquet (non-adaptive paths), adaptive_runs.parquet (our methods), queries.parquet
Output:  results.csv, printed table by (selectivity, correlation, method)

Run:  python -m eval.results
"""
import pandas as pd

from common import artifacts_dir, load_config


def main():
    cfg = load_config()
    target = cfg["workload"]["recall_target"]
    art = artifacts_dir(cfg)

    queries = pd.read_parquet(art / "queries.parquet")
    runs = pd.read_parquet(art / "runs.parquet")
    adaptive = pd.read_parquet(art / "adaptive_runs.parquet")
    test_ids = set(adaptive["qid"])           # same queries for every method

    runs = runs[runs["qid"].isin(test_ids)]
    good = runs[runs["recall"] >= target]
    oracle = good.groupby("qid")["ms"].min().rename("oracle_ms")

    allruns = pd.concat([runs, adaptive.drop(columns=["bailed"])], ignore_index=True)
    allruns = allruns.merge(oracle, on="qid").merge(
        queries[["qid", "selectivity", "correlation"]], on="qid")
    allruns["regret_ms"] = allruns["ms"] - allruns["oracle_ms"]
    allruns["violation"] = allruns["recall"] < target

    table = allruns.groupby(["selectivity", "correlation", "path"]).agg(
        n=("qid", "size"), mean_ms=("ms", "mean"),
        p99_ms=("ms", lambda s: s.quantile(0.99)), mean_pages=("pages", "mean"),
        violation_rate=("violation", "mean"), mean_regret_ms=("regret_ms", "mean")).round(3)
    table.to_csv(art / "results.csv")
    print(table.to_string())

    overall = allruns.groupby("path").agg(mean_ms=("ms", "mean"), mean_pages=("pages", "mean"),
                                          violation_rate=("violation", "mean"),
                                          mean_regret_ms=("regret_ms", "mean")).round(3)
    print("\nOverall (all test queries):")
    print(overall.to_string())


if __name__ == "__main__":
    main()
