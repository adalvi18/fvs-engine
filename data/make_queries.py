"""Pick the query set: for every (selectivity, correlation) pair, train/val/test queries.

Correlation is MEASURED, not assumed. For each query vector and each selectivity s we
look at its `local_neighbors` nearest table vectors (exact, brute force) and compute the
fraction that passes the filter, the local selectivity:

    positive  local_sel >= min(positive_ratio * s, positive_cap)
    negative  local_sel <= negative_ratio * s

Queries are split into train/val/test by GROUP (held-out base vector), never by row,
so near-identical queries cannot leak across splits.

Run:  python -m data.make_queries
Writes data/artifacts/queries.parquet with columns
    qid, qidx, group, split, selectivity, filter_max, correlation, local_sel
(qidx indexes into data/artifacts/query_vecs.npy)
"""
import json

import numpy as np
import pandas as pd

from common import artifacts_dir, load_config


def main():
    cfg = load_config()
    w = cfg["workload"]
    art = artifacts_dir(cfg)
    rng = np.random.default_rng(cfg["data"]["seed"] + 1)

    table = np.load(art / "table_vectors.npy")
    age = np.load(art / "table_age.npy")
    q_vecs = np.load(art / "query_vecs.npy")
    q_groups = np.load(art / "query_groups.npy")
    selectivity = json.loads((art / "selectivity.json").read_text())

    # exact top-L neighbors (unit vectors, so inner product order = L2 order)
    n_nn = w["local_neighbors"]
    top = np.empty((len(q_vecs), n_nn), dtype=np.int64)
    for start in range(0, len(q_vecs), 256):
        scores = q_vecs[start:start + 256] @ table.T
        top[start:start + 256] = np.argpartition(-scores, n_nn, axis=1)[:, :n_nn]

    # split by group
    groups = rng.permutation(np.unique(q_groups))
    fr = w["split_fractions"]
    n_tr = int(fr["train"] * len(groups))
    n_va = int(fr["val"] * len(groups))
    split_of_group = {}
    for g in groups[:n_tr]:
        split_of_group[g] = "train"
    for g in groups[n_tr:n_tr + n_va]:
        split_of_group[g] = "val"
    for g in groups[n_tr + n_va:]:
        split_of_group[g] = "test"
    q_split = np.array([split_of_group[g] for g in q_groups])

    rows = []
    for s in w["selectivities"]:
        filter_max = selectivity[str(s)]["filter_max"]
        local = (age[top] < filter_max).mean(axis=1)
        pos_cut = min(w["positive_ratio"] * s, w["positive_cap"])
        neg_cut = w["negative_ratio"] * s
        label = np.where(local >= pos_cut, "positive", np.where(local <= neg_cut, "negative", "mid"))

        for corr in w["correlations"]:
            for split, quota in w["queries_per_setting"].items():
                pool = np.flatnonzero((label == corr) & (q_split == split))
                take = rng.choice(pool, size=min(quota, len(pool)), replace=False)
                if len(take) < quota:
                    print(f"WARNING s={s:.0%} {corr:8s} {split:5s}: only {len(take)}/{quota} queries "
                          "(add query_variants_per_group or loosen the ratios in config.yaml)")
                for qi in take:
                    rows.append({
                        "qidx": int(qi), "group": int(q_groups[qi]), "split": split,
                        "selectivity": s, "filter_max": filter_max, "correlation": corr,
                        "local_sel": float(local[qi]),
                    })

    df = pd.DataFrame(rows)
    df.insert(0, "qid", np.arange(len(df)))
    df.to_parquet(art / "queries.parquet", index=False)

    print(df.groupby(["selectivity", "correlation", "split"]).size().unstack("split"))
    print(f"wrote {len(df)} queries to {art / 'queries.parquet'}")


if __name__ == "__main__":
    main()
