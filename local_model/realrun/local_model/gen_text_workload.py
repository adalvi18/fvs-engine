"""
Stage 2 workload: filters derived from the REAL PathVQA text (no planted correlation). LOCAL ONLY.

  python local_model/gen_text_workload.py [--queries 50] [--per-query 12] [--seed 42]

Row attributes (each becomes an integer tag in pathvqa.fvs_tags):
  - answer type: ans_yes / ans_no / ans_open
  - split: split_train / split_validation / split_test
  - question keywords: data-driven, every word (>= 4 letters, not a stopword) that
    appears in 0.3%-25% of questions (top 60 by frequency), e.g. organ and finding terms
Workload entries (query vector + filter):
  - query vectors: 50 random images' CLIP vectors + the same small noise as the
    synthetic generator (a similar, not identical, image)
  - per query: 6 single-attribute filters + 6 two-attribute conjunctions (joint
    count >= 30 rows), drawn at random, so selectivity and correlation are whatever
    the data gives.
  - selectivity column = bucket midpoint (0.005 / 0.02 / 0.08 / 0.3) of the true
    fraction; correlation = MEASURED: share of the query's 500 nearest rows that
    match vs the global share (> 1.5x positive, < 0.67x negative, else none).
    These are for reporting only; the model never sees them.
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
import psycopg2.extras

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import config
from utils.workload import parse_pg_vector

STOP = set("""what which where when does this that there these those with from have been were show shows
shown into about image images picture pictures seen present presence other their than they them some
most more also only each could would should following used using does""".split())
BUCKETS = [(0.0, 0.01, 0.005), (0.01, 0.04, 0.02), (0.04, 0.15, 0.08), (0.15, 1.01, 0.3)]


def attributes(df: pd.DataFrame) -> tuple[dict[str, np.ndarray], list[str]]:
    a = df["answer"].str.strip().str.lower()
    attrs = {"ans_yes": (a == "yes").values, "ans_no": (a == "no").values,
             "ans_open": (~a.isin(["yes", "no"])).values}
    for s in ["train", "validation", "test"]:
        attrs[f"split_{s}"] = (df["split"] == s).values
    toks = df["question"].str.lower().map(lambda q: set(re.findall(r"[a-z]{4,}", q)) - STOP)
    cnt = Counter(t for ts in toks for t in ts)
    n = len(df)
    kw = [w for w, c in cnt.most_common() if 0.003 * n <= c <= 0.25 * n][:60]
    for w in kw:
        attrs[f"q_{w}"] = toks.map(lambda ts, w=w: w in ts).values
    return attrs, kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=50)
    ap.add_argument("--per-query", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--noise", type=float, default=0.1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    T = config.TABLE_NAME

    conn = psycopg2.connect(**config.DB_CONFIG)
    with conn.cursor() as cur:
        cur.execute(f"SELECT id, image_id, question, answer, split, {config.VECTOR_COLUMN}::text FROM {T} ORDER BY id")
        rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=["id", "image_id", "question", "answer", "split", "emb"])
    X = np.stack([parse_pg_vector(e) for e in df["emb"]]).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    attrs, kw = attributes(df)
    names = list(attrs)
    tag_id = {nm: i + 1 for i, nm in enumerate(names)}
    M = np.stack([attrs[nm] for nm in names], axis=1)        # rows x attrs
    N = len(df)
    print(f"  {N:,} rows, {len(names)} attributes; keywords: {', '.join(kw[:15])}, ...")

    # candidate filters
    singles = [(nm,) for nm in names if attrs[nm].sum() >= 30]
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if names[i][:5] == names[j][:5] and names[i].startswith(("ans_", "split")):
                continue                                         # mutually exclusive
            c = int((M[:, i] & M[:, j]).sum())
            if c >= 30:
                pairs.append((names[i], names[j]))
    print(f"  {len(singles)} single filters, {len(pairs)} two-attribute filters with >= 30 rows")

    # query vectors: random distinct images + noise
    first_rows = df.drop_duplicates("image_id").index.values
    base = rng.choice(first_rows, a.queries, replace=False)
    Q = X[base] + rng.normal(scale=a.noise / np.sqrt(X.shape[1]), size=(a.queries, X.shape[1]))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    entries = []
    half = a.per_query // 2
    for qi in range(a.queries):
        near = np.argsort(1.0 - X @ Q[qi])[:500]
        picks = [singles[i] for i in rng.choice(len(singles), half, replace=False)] + \
                [pairs[i] for i in rng.choice(len(pairs), a.per_query - half, replace=False)]
        for f in picks:
            m = np.all(M[:, [names.index(x) for x in f]], axis=1)
            sel = m.mean()
            ratio = m[near].mean() / sel
            corr = "positive" if ratio > 1.5 else "negative" if ratio < 0.67 else "none"
            bucket = next(mid for lo, hi, mid in BUCKETS if lo <= sel < hi)
            entries.append({"query_id": qi, "vec": Q[qi], "filter": f, "kind": "single" if len(f) == 1 else "conjunction",
                            "selectivity": bucket, "true_sel": sel, "correlation": corr,
                            "corr_ratio": ratio, "n_matching": int(m.sum())})

    with conn.cursor() as cur:
        cur.execute("TRUNCATE fvs_workload RESTART IDENTITY")
        for e in entries:
            cur.execute("""INSERT INTO fvs_workload (query_id, query_vec, selectivity, correlation, n_matching, kind, filter_tags)
                           VALUES (%s, %s::vector, %s, %s, %s, %s, %s)""",
                        (e["query_id"], "[" + ",".join(f"{x:.6f}" for x in e["vec"]) + "]", e["selectivity"],
                         e["correlation"], e["n_matching"], e["kind"], [tag_id[x] for x in e["filter"]]))
        row_tags = [[tag_id[names[j]] for j in np.flatnonzero(M[i])] for i in range(N)]
        psycopg2.extras.execute_values(
            cur, f"UPDATE {T} p SET fvs_tags = t.tags FROM (VALUES %s) AS t(id, tags) WHERE p.id = t.id",
            [(int(i), t) for i, t in zip(df["id"], row_tags)], template="(%s, %s::int[])", page_size=2000)
        cur.execute(f"CLUSTER {T} USING {T}_pkey")
    conn.commit()
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f"VACUUM ANALYZE {T}")
    conn.close()

    out = pd.DataFrame([{k: v for k, v in e.items() if k != "vec"} for e in entries])
    out.insert(0, "tag", range(1, len(out) + 1))
    out["filter"] = out["filter"].map(" & ".join)
    out.to_csv(ROOT / "data" / "workload.csv", index=False)
    np.save(ROOT / "data" / "workload_vectors.npy", Q.astype(np.float32))
    print(f"  ✓ {len(out)} entries")
    print(pd.crosstab([out.kind, out.selectivity], out.correlation, margins=True).to_string())


if __name__ == "__main__":
    main()
