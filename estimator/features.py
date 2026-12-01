"""Probe features (the Estimator's inputs).

For each query we run probe(): the first `probe_rows` neighbors from the HNSW cursor, each
with a valid flag. The features below are computed from those rows only, exactly the same
way at training time and at run time (train/serve must match).

Run:  python -m estimator.features        -> data/artifacts/features.parquet
Only queries that appear in traces.parquet are processed (run the Oracle first).
"""
import numpy as np
import pandas as pd

from common import artifacts_dir, connect, load_config, run_measured, vec_literal

FEATURE_COLUMNS = [
    "valid_ratio",          # share of the probe rows that pass the filter (E2E: rho_pilot)
    "recent_valid_ratio",   # same, over the last `recent` rows (stand-in for E2E's queue ratio)
    "first_valid_rank",     # position of the first valid row (n + 1 if none)
    "closest_dist",         # distance of the closest row, valid or not
    "closest_valid_dist",   # distance of the closest valid row (NaN if none)
    "kth_valid_dist",       # distance of the k-th closest valid row (NaN if fewer than k)
    "gap",                  # closest_valid_dist - closest_dist (NaN if no valid row)
    "dist_mean", "dist_var", "dist_p25", "dist_p50", "dist_p75",
    "probe_pages",          # pages accessed by the probe itself
    "k", "recall_target",
]


def probe_features(probe_rows, probe_pages, k, recall_target, recent=20):
    """probe_rows: list of (rank, item_id, distance, valid) from probe()."""
    dist = np.array([r[2] for r in probe_rows], dtype=float)
    valid = np.array([r[3] for r in probe_rows], dtype=bool)
    n = len(dist)
    valid_dist = np.sort(dist[valid])
    closest_valid = valid_dist[0] if len(valid_dist) else np.nan
    return {
        "valid_ratio": valid.mean(),
        "recent_valid_ratio": valid[-recent:].mean(),
        "first_valid_rank": int(np.argmax(valid)) + 1 if valid.any() else n + 1,
        "closest_dist": dist.min(),
        "closest_valid_dist": closest_valid,
        "kth_valid_dist": valid_dist[k - 1] if len(valid_dist) >= k else np.nan,
        "gap": closest_valid - dist.min() if len(valid_dist) else np.nan,
        "dist_mean": dist.mean(),
        "dist_var": dist.var(),
        "dist_p25": np.percentile(dist, 25),
        "dist_p50": np.percentile(dist, 50),
        "dist_p75": np.percentile(dist, 75),
        "probe_pages": probe_pages,
        "k": k,
        "recall_target": recall_target,
    }


def main():
    cfg = load_config()
    k = cfg["workload"]["k"]
    target = cfg["workload"]["recall_target"]
    n_probe = cfg["search"]["probe_rows"]
    art = artifacts_dir(cfg)

    q_vecs = np.load(art / "query_vecs.npy")
    queries = pd.read_parquet(art / "queries.parquet")
    if (art / "traces.parquet").exists():
        done = pd.read_parquet(art / "traces.parquet", columns=["qid"])["qid"].unique()
        queries = queries[queries["qid"].isin(done)]

    conn = connect(cfg)
    rows = []
    for n, q in enumerate(queries.itertuples(index=False), start=1):
        probe, pages, ms, _ = run_measured(
            conn, "SELECT rank, item_id, distance, valid FROM probe(%s::vector, %s, %s)",
            (vec_literal(q_vecs[q.qidx]), q.filter_max, n_probe))
        feats = probe_features(probe, pages, k, target)
        feats.update({"qid": q.qid, "probe_ms": ms})
        rows.append(feats)
        if n % 100 == 0:
            print(f"  {n}/{len(queries)} probes")

    out = pd.DataFrame(rows)
    out.to_parquet(art / "features.parquet", index=False)
    print(f"wrote features.parquet ({len(out)} rows, {len(FEATURE_COLUMNS)} features)")


if __name__ == "__main__":
    main()
