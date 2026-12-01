"""
Probe: cheap per-query features for the GBDT budget model (Pranay's half).
LOCAL ONLY: this folder is excluded via .git/info/exclude and never pushed.

Two sources of evidence, both measured before the search runs:

1. Sample synopsis (client side, built once offline)
   A fixed Bernoulli sample of the table (default 10% = ~5K rows): each row's
   tags and embedding, held in memory. For comparison, PostgreSQL's ANALYZE
   samples 30K rows (300 x default_statistics_target), but keeps only
   per-column stats, so it can't see joint (multi-tag) selectivity or where
   matching rows sit in vector space. The sample can see both:
     - joint selectivity  = share of sampled rows matching ALL filter tags
     - local selectivity  = share of the query's nearest sampled rows that
                            match: what HNSW will actually see near the query
     - their ratio        = correlation between the filter and the query
   Costs 0 database pages per query: one 5K x 512 matrix-vector product.

2. Planner statistics (EXPLAIN only, no table pages read)
     - the planner's row estimate for the filter (its view of selectivity)
     - its cost estimate for the exact fallback plan and for its chosen plan

Not used as features (they're the answers): true selectivity, correlation,
n_matching, kind, tag id.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from utils.workload import filter_clause, parse_pg_vector, vec_to_pg_literal

SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "sample_synopsis.npz"
LOCAL_M = (50, 200, 1000)     # neighbourhood sizes for local selectivity

FEATURE_NAMES = [
    "n_tags", "k",
    "log_planner_sel", "log_planner_fallback_cost", "log_planner_chosen_cost", "planner_picks_index",
    "log_sample_sel", "sample_matches",
    *[f"local_sel_{m}" for m in LOCAL_M],
    "log_corr_ratio_200", "log_corr_ratio_1000",
    "first_match_rank_frac", "d_nn_all", "d_nn_match", "d_gap",
    "log_est_hnsw_visits", "log_sel_ratio_sample_vs_planner",
]


def build_sample(conn, pct: float = 10.0, seed: int = 1) -> dict:
    """Draw the synopsis (offline; reads the table once)."""
    with conn.cursor() as cur:
        cur.execute(f"SELECT reltuples::bigint FROM pg_class WHERE relname = %s", (config.TABLE_NAME,))
        n_total = int(cur.fetchone()[0])
        cur.execute(f"""SELECT {config.ID_COLUMN}, fvs_tags, {config.VECTOR_COLUMN}::text
                        FROM {config.TABLE_NAME} TABLESAMPLE BERNOULLI (%s) REPEATABLE (%s)""",
                    (pct, seed))
        rows = cur.fetchall()
    conn.rollback()
    ids = np.array([r[0] for r in rows])
    emb = np.stack([parse_pg_vector(r[2]) for r in rows]).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    tags = np.empty(len(rows), dtype=object)
    tags[:] = [np.array(r[1], dtype=np.int64) for r in rows]
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SAMPLE_PATH, ids=ids, emb=emb, tags=tags, n_total=n_total, pct=pct)
    print(f"  ✓ Sample synopsis: {len(rows)} rows ({pct}% of {n_total}), "
          f"{emb.nbytes / 1e6:.1f} MB embeddings -> {SAMPLE_PATH.name}")
    return load_sample()


def load_sample() -> dict:
    z = np.load(SAMPLE_PATH, allow_pickle=True)
    s = {k: z[k] for k in z.files}
    # inverted index: tag -> boolean mask over sample rows
    inv: dict[int, np.ndarray] = {}
    for i, ts in enumerate(s["tags"]):
        for t in ts:
            inv.setdefault(int(t), np.zeros(len(s["ids"]), bool))[i] = True
    s["inv"] = inv
    s["n_total"] = int(s["n_total"])
    return s


# Lean probe: sample features only, no EXPLAIN round trips (0 DB calls).
LEAN_FEATURES = ["log_sample_sel", "sample_matches",
                 *[f"local_sel_{m}" for m in LOCAL_M],
                 "log_corr_ratio_200", "log_corr_ratio_1000",
                 "first_match_rank_frac", "d_nn_all", "d_nn_match", "d_gap", "log_est_hnsw_visits"]


class Probe:
    def __init__(self, sample: dict | None = None, lean: bool = False):
        self.lean = lean
        self.s = sample or load_sample()
        self.n = len(self.s["ids"])
        self.last_ms = 0.0
        self.last_pages = 0

    # ── planner side (EXPLAIN only) ──────────────────────────────────────────
    def _planner(self, conn, lit: str, k: int, ftags) -> tuple[float, float, float, float]:
        where = filter_clause(ftags)
        q = (f"SELECT {config.ID_COLUMN} FROM {config.TABLE_NAME} {where} "
             f"ORDER BY {config.VECTOR_COLUMN} <=> %s::vector LIMIT %s")
        with conn.cursor() as cur:
            cur.execute("SELECT fvs_pages_for(fvs_budget_rel_oids())")
            p0 = cur.fetchone()[0]
            # filter row estimate
            cur.execute(f"EXPLAIN (FORMAT JSON) SELECT 1 FROM {config.TABLE_NAME} {where}")
            rows_est = float(cur.fetchone()[0][0]["Plan"]["Plan Rows"])
            # chosen plan (HNSW settings as in every real run)
            from utils.workload import apply_hnsw_settings
            apply_hnsw_settings(cur)
            cur.execute("EXPLAIN (FORMAT JSON) " + q, (lit, k))
            plan = cur.fetchone()[0][0]["Plan"]
            chosen_cost = float(plan["Total Cost"])
            picks_index = float(config.INDEX_NAME in str(plan))
            # exact fallback (no index scans) — same as the planner-estimate baseline
            cur.execute("SET LOCAL enable_indexscan = OFF")
            cur.execute("EXPLAIN (FORMAT JSON) " + q, (lit, k))
            fb_cost = float(cur.fetchone()[0][0]["Plan"]["Total Cost"])
            cur.execute("SELECT fvs_pages_for(fvs_budget_rel_oids())")
            self.last_pages = int(cur.fetchone()[0] - p0)
        conn.rollback()
        return rows_est / self.s["n_total"], fb_cost, chosen_cost, picks_index

    # ── sample side (in memory) ──────────────────────────────────────────────
    def _match_mask(self, ftags) -> np.ndarray:
        if not ftags:
            return np.ones(self.n, bool)
        m = np.ones(self.n, bool)
        for t in ftags:
            m &= self.s["inv"].get(int(t), np.zeros(self.n, bool))
        return m

    def features(self, query_vec: np.ndarray, context: dict) -> np.ndarray:
        t0 = time.perf_counter()
        conn, ftags, k = context["conn"], context.get("filter_tags"), context.get("k", config.DEFAULT_K)
        if self.lean:
            p_sel, fb_cost, ch_cost, picks = np.nan, np.nan, np.nan, np.nan
            self.last_pages = 0
        else:
            p_sel, fb_cost, ch_cost, picks = self._planner(conn, vec_to_pg_literal(query_vec), k, ftags)

        q = query_vec / np.linalg.norm(query_vec)
        dist = 1.0 - self.s["emb"] @ q.astype(np.float32)          # cosine distance
        order = np.argsort(dist)
        match = self._match_mask(ftags)
        m_sorted = match[order]
        n_match = int(match.sum())
        s_sel = (n_match + 0.5) / (self.n + 1.0)                    # smoothed
        local = [float(m_sorted[:m].mean()) for m in LOCAL_M]
        loc200 = (m_sorted[:200].sum() + 0.5) / 201.0
        loc1000 = (m_sorted[:1000].sum() + 0.5) / 1001.0
        first = int(np.argmax(m_sorted)) if n_match else self.n
        d_all = float(dist[order[0]])
        d_match = float(dist[match].min()) if n_match else 2.0
        # HNSW (strict order) must walk past ~k / local_sel candidates
        est_visits = k / loc200

        f = np.array([
            len(ftags or []), k,
            *((np.nan,) * 4 if self.lean else
              (np.log(max(p_sel, 1e-6)), np.log(max(fb_cost, 1.0)), np.log(max(ch_cost, 1.0)), picks)),
            np.log(s_sel), n_match,
            *local,
            np.log(loc200 / s_sel), np.log(loc1000 / s_sel),
            first / self.n, d_all, d_match, d_match - d_all,
            np.log(est_visits), np.log(s_sel / max(p_sel, 1e-6)) if not self.lean else np.nan,
        ], dtype=np.float64)
        if self.lean:
            f = f[[FEATURE_NAMES.index(n) for n in LEAN_FEATURES]]
        self.last_ms = (time.perf_counter() - t0) * 1000
        return f
