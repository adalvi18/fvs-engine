"""
Phase 1 — Filtered Workload Generator (Label Interference)
===========================================================
Creates the filtered queries that the Oracle, the cursor sandbox and the FVS
engine all run. Each workload entry is a (query vector, filter tag) pair;
a row matches the filter iff  fvs_tags @> ARRAY[tag].

Method (Lu et al., SIGMOD'26 §4.2): for every query, rank all rows by
distance to the query, then choose which rows satisfy the filter by sampling
from that ranking:

  positive  — sample from the nearest third, biased toward the nearest
              (the filter agrees with the embedding neighbourhood: easy)
  none      — uniform random rows
  negative  — sample from the whole ranking, biased toward the FARTHEST
              (the query's neighbourhood is empty of matches: the
              "label interference" case that makes HNSW thrash)

Selectivity = fraction of rows that match.

Two kinds of entries:

  single       filter = {tag}. The planner estimates its selectivity well
               (GIN statistics), so it picks a sensible plan by itself.
  conjunction  filter = {a, b}: two BROAD tags, each on ~30% of rows, whose
               overlap is exactly the matching set (1%, sampled by
               correlation as above). The planner assumes the tags are
               independent and estimates 30% x 30% = 9%, so it treats a 1%
               filter as a 9% one and picks the HNSW index. With negative
               correlation that thrashes. This models real multi-attribute
               filters ("organ = liver AND stain = H&E") whose attributes are
               correlated: the hard-to-estimate workload.

Outputs
───────
  • pathvqa.fvs_tags    — per-row tag arrays (DB)
  • fvs_workload        — one row per entry: query vector, kind, filter_tags,
                          selectivity, correlation
  • data/workload.csv, data/workload_vectors.npy — same, for Pranay's probe

Usage
─────
  python phase1_oracle/generate_workload.py
  python phase1_oracle/generate_workload.py --queries 50 \
      --selectivities 0.01,0.1,0.5 --correlations positive,none,negative

Note: rewriting fvs_tags touches every matching row, so the HNSW index is
dropped and rebuilt around the update (much faster than updating it in place).
"""

import argparse
import csv
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from utils.workload import parse_pg_vector, vec_to_pg_literal

try:
    import numpy as np
    import psycopg2
except ImportError:
    sys.exit("❌  pip install psycopg2-binary numpy")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ─────────────────────────────────────────────────────────────────────────────
#  SAMPLING
# ─────────────────────────────────────────────────────────────────────────────

def weighted_sample_without_replacement(rng, candidates: np.ndarray,
                                        log_weights: np.ndarray, n: int) -> np.ndarray:
    """Efraimidis–Spirakis via Gumbel-top-k: exact, O(N)."""
    if n >= len(candidates):
        return candidates.copy()
    keys = log_weights + rng.gumbel(size=len(candidates))
    top = np.argpartition(-keys, n - 1)[:n]
    return candidates[top]


def sample_matching_rows(rng, order: np.ndarray, dist_sorted: np.ndarray,
                         n: int, correlation: str) -> np.ndarray:
    """
    order        — row indices sorted by distance to the query (nearest first)
    dist_sorted  — distances in the same order
    Returns indices (into the row arrays) of rows that satisfy the filter.
    """
    N = len(order)
    n = max(1, min(n, N))

    if correlation == "none":
        return rng.choice(N, n, replace=False)

    if correlation == "positive":
        pool = max(N // 3, min(N, 2 * n))          # nearest third (or 2n if larger)
        d = dist_sorted[:pool]
        temp = max(float(d.std()), 1e-6)
        logw = -(d - d.min()) / temp                # nearer → heavier
        return weighted_sample_without_replacement(rng, order[:pool], logw, n)

    if correlation == "negative":
        d = dist_sorted
        temp = max(float(d.std()), 1e-6)
        logw = (d - d.max()) / temp                 # farther → heavier
        return weighted_sample_without_replacement(rng, order, logw, n)

    raise ValueError(f"Unknown correlation: {correlation!r}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def generate(num_queries: int, selectivities: list[float], correlations: list[str],
             seed: int, noise: float, conjunction: bool = True,
             conj_selectivity: float = config.WORKLOAD_CONJ_SELECTIVITY,
             conj_tag_freq: float = config.WORKLOAD_CONJ_TAG_FREQ):
    rng = np.random.default_rng(seed)
    conn = psycopg2.connect(**config.DB_CONFIG)
    T, V, ID, F = config.TABLE_NAME, config.VECTOR_COLUMN, config.ID_COLUMN, config.FILTER_COLUMN

    # ── Load all embeddings ──────────────────────────────────────────────────
    t0 = time.time()
    with conn.cursor() as cur:
        cur.execute(f"SELECT to_regclass('fvs_workload') IS NOT NULL")
        if not cur.fetchone()[0]:
            sys.exit("❌  fvs_workload missing. Run: psql -d pathvqa -f sql/schema.sql")
        cur.execute(f"SELECT {ID}, {V}::text FROM {T} ORDER BY {ID}")
        rows = cur.fetchall()
    conn.rollback()
    if not rows:
        sys.exit("❌  pathvqa is empty. Load data first (load_dataset.py).")
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    X = np.stack([parse_pg_vector(r[1]) for r in rows])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    N = len(ids)
    print(f"  ✓ Loaded {N:,} embeddings ({time.time() - t0:.1f}s)")

    # ── Query vectors: perturbed table rows (so no query is an exact row) ────
    base = rng.choice(N, num_queries, replace=False)
    Q = X[base] + rng.normal(scale=noise / np.sqrt(X.shape[1]), size=(num_queries, X.shape[1]))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    # ── Sample matching rows per (query, selectivity, correlation) ───────────
    entries = []          # (query_id, vec, sel, corr, matching row indices)
    for qi in range(num_queries):
        dist = 1.0 - X @ Q[qi]                       # cosine distance
        order = np.argsort(dist, kind="stable")
        dist_sorted = dist[order]
        for sel in selectivities:
            for corr in correlations:
                n = int(round(sel * N))
                idx = sample_matching_rows(rng, order, dist_sorted, n, corr)
                entries.append((qi, Q[qi], sel, corr, idx))
    print(f"  ✓ Sampled {len(entries):,} single-tag entries "
          f"({num_queries} queries × {len(selectivities)} selectivities × {len(correlations)} correlations)")

    # ── Conjunction entries (hard to estimate) — own RNG stream, so the
    #    single-tag entries above are identical with or without them ────────
    conj = []             # (query_id, vec, sel, corr, matching idx, only-a idx, only-b idx)
    if conjunction:
        rng2 = np.random.default_rng(seed + 1)
        n_match = int(round(conj_selectivity * N))
        n_broad = int(round(conj_tag_freq * N))
        if 2 * (n_broad - n_match) > N - n_match:
            sys.exit("❌  WORKLOAD_CONJ_TAG_FREQ too high: the two broad tags can't be disjoint outside the match set")
        for qi in range(num_queries):
            dist = 1.0 - X @ Q[qi]
            order = np.argsort(dist, kind="stable")
            for corr in correlations:
                m = sample_matching_rows(rng2, order, dist[order], n_match, corr)
                rest = rng2.permutation(np.setdiff1d(np.arange(N), m))
                only_a = rest[:n_broad - n_match]
                only_b = rest[n_broad - n_match:2 * (n_broad - n_match)]
                conj.append((qi, Q[qi], conj_selectivity, corr, m, only_a, only_b))
        print(f"  ✓ Sampled {len(conj):,} conjunction entries ({num_queries} queries × "
              f"{len(correlations)} correlations; 2 tags × {conj_tag_freq:.0%} rows each, "
              f"overlap {conj_selectivity:.1%})")

    # ── Write fvs_workload, collect per-row tag lists ────────────────────────
    row_tags: list[list[int]] = [[] for _ in range(N)]
    exported = []         # rows for data/workload.csv
    with conn.cursor() as cur:
        cur.execute("ALTER TABLE fvs_workload ADD COLUMN IF NOT EXISTS kind TEXT NOT NULL DEFAULT 'single'")
        cur.execute("ALTER TABLE fvs_workload ADD COLUMN IF NOT EXISTS filter_tags INT[]")
        cur.execute("TRUNCATE fvs_workload RESTART IDENTITY")
        for qi, vec, sel, corr, idx in entries:
            cur.execute("""
                INSERT INTO fvs_workload (query_id, query_vec, selectivity, correlation, n_matching, kind)
                VALUES (%s, %s::vector, %s, %s, %s, 'single') RETURNING tag
            """, (qi, vec_to_pg_literal(vec), sel, corr, len(idx)))
            tag = cur.fetchone()[0]
            cur.execute("UPDATE fvs_workload SET filter_tags = ARRAY[tag] WHERE tag = %s", (tag,))
            for i in idx:
                row_tags[i].append(tag)
            exported.append([tag, qi, "single", sel, corr, len(idx), str(tag)])
        for j, (qi, vec, sel, corr, m, only_a, only_b) in enumerate(conj):
            a = config.WORKLOAD_CONJ_TAG_BASE + 2 * j
            b = a + 1
            cur.execute("""
                INSERT INTO fvs_workload (query_id, query_vec, selectivity, correlation, n_matching,
                                          kind, filter_tags)
                VALUES (%s, %s::vector, %s, %s, %s, 'conjunction', %s) RETURNING tag
            """, (qi, vec_to_pg_literal(vec), sel, corr, len(m), [a, b]))
            tag = cur.fetchone()[0]
            for i in m:
                row_tags[i].extend((a, b))
            for i in only_a:
                row_tags[i].append(a)
            for i in only_b:
                row_tags[i].append(b)
            exported.append([tag, qi, "conjunction", sel, corr, len(m), f"{a};{b}"])
    conn.commit()

    # ── Rewrite fvs_tags (drop HNSW first; rebuilding beats 50K index inserts)
    t0 = time.time()
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f"DROP INDEX IF EXISTS {config.INDEX_NAME}")
        cur.execute("CREATE TEMP TABLE _fvs_row_tags (id BIGINT PRIMARY KEY, tags INT[])")
        buf = io.StringIO()
        for rid, tags in zip(ids, row_tags):
            buf.write(f"{rid}\t{{{','.join(map(str, tags))}}}\n")
        buf.seek(0)
        cur.copy_from(buf, "_fvs_row_tags", columns=("id", "tags"))
        cur.execute(f"""
            UPDATE {T} p SET {F} = t.tags
            FROM _fvs_row_tags t
            WHERE p.{ID} = t.id AND p.{F} IS DISTINCT FROM t.tags
        """)
        print(f"  ✓ Updated fvs_tags on {cur.rowcount:,} rows ({time.time() - t0:.1f}s)")
        cur.execute("DROP TABLE _fvs_row_tags")

        # Rewriting every row leaves the old versions behind; plain VACUUM
        # marks them reusable but keeps the file size, so seqscan page counts
        # would grow with every rerun. CLUSTER rewrites the table compactly AND
        # sorted by id, so the physical row order (which decides heap pages
        # per query and the HNSW build order) is identical on every rerun with
        # the same parameters. (HNSW is already dropped; only small indexes
        # are rebuilt.)
        t0 = time.time()
        cur.execute(f"CLUSTER {T} USING {T}_pkey")
        print(f"  ✓ Compacted {T}, rows in id order ({time.time() - t0:.1f}s)")

        t0 = time.time()
        cur.execute("SET maintenance_work_mem = '512MB'")
        cur.execute(f"""
            CREATE INDEX {config.INDEX_NAME} ON {T}
            USING hnsw ({V} vector_cosine_ops)
            WITH (m = {int(config.HNSW_M)}, ef_construction = {int(config.HNSW_EF_CONSTRUCT)})
        """)
        print(f"  ✓ Rebuilt {config.INDEX_NAME} ({time.time() - t0:.1f}s)")
        cur.execute(f"VACUUM ANALYZE {T}")
    conn.close()

    # ── Export for Pranay's probe ────────────────────────────────────────────
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "workload.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "query_id", "kind", "selectivity", "correlation", "n_matching",
                    "filter_tags"])
        w.writerows(exported)
    np.save(DATA_DIR / "workload_vectors.npy", Q.astype(np.float32))
    print(f"  ✓ Exported data/workload.csv and data/workload_vectors.npy (row = query_id)")


def main():
    p = argparse.ArgumentParser(description="Generate the filtered (label-interference) workload")
    p.add_argument("--queries", type=int, default=config.WORKLOAD_NUM_QUERIES)
    p.add_argument("--selectivities", type=str,
                   default=",".join(map(str, config.WORKLOAD_SELECTIVITIES)))
    p.add_argument("--correlations", type=str, default=",".join(config.WORKLOAD_CORRELATIONS))
    p.add_argument("--seed", type=int, default=config.WORKLOAD_SEED)
    p.add_argument("--noise", type=float, default=0.1,
                   help="Query perturbation (relative norm of added noise)")
    p.add_argument("--no-conjunction", action="store_true",
                   help="Skip the hard-to-estimate two-tag (conjunction) entries")
    p.add_argument("--conj-selectivity", type=float, default=config.WORKLOAD_CONJ_SELECTIVITY,
                   help="Two-tag entries: fraction of rows matching both tags")
    p.add_argument("--conj-tag-freq", type=float, default=config.WORKLOAD_CONJ_TAG_FREQ,
                   help="Two-tag entries: fraction of rows carrying each tag")
    a = p.parse_args()

    print(f"\n{'=' * 60}\n  FVS ENGINE — Filtered Workload Generator\n{'=' * 60}")
    generate(
        num_queries=a.queries,
        selectivities=[float(s) for s in a.selectivities.split(",")],
        correlations=[c.strip() for c in a.correlations.split(",")],
        seed=a.seed,
        noise=a.noise,
        conjunction=not a.no_conjunction,
        conj_selectivity=a.conj_selectivity,
        conj_tag_freq=a.conj_tag_freq,
    )
    print("\n  ✓ Done. Next: oracle_baseline.py (runs the filtered workload)\n")


if __name__ == "__main__":
    main()
