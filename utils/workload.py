"""
Shared helpers for the filtered workload (used by Phases 1-4).

A workload entry is one filtered vector query:
    tag          — entry id (the key used in every results CSV)
    kind         — 'single' (one tag) | 'conjunction' (two broad tags whose
                   overlap is the match set; the planner misestimates it)
    filter_tags  — list[int]; matching rows satisfy  fvs_tags @> filter_tags
    query_id     — which query vector it uses
    vec          — the query vector (np.ndarray)
    selectivity  — target fraction of rows that match the filter
    correlation  — 'positive' | 'none' | 'negative'
    n_matching   — actual number of matching rows

Entries are created by phase1_oracle/generate_workload.py.
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def vec_to_pg_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def parse_pg_vector(text: str) -> np.ndarray:
    return np.array(text.strip("[]").split(","), dtype=np.float32)


def apply_hnsw_settings(cur, local: bool = True):
    """
    Apply the HNSW runtime settings from config to the current transaction
    (local=True, reset on commit/rollback) or session (local=False).
    Must run inside the same transaction as the vector query when local=True.
    """
    scope = "LOCAL " if local else ""
    cur.execute(f"SET {scope}hnsw.ef_search = {int(config.HNSW_EF_SEARCH)}")
    cur.execute(f"SET {scope}hnsw.iterative_scan = {config.HNSW_ITERATIVE_SCAN}")
    cur.execute(f"SET {scope}hnsw.max_scan_tuples = {int(config.HNSW_MAX_SCAN_TUPLES)}")


def filter_clause(tags, alias: str = "") -> str:
    """
    SQL WHERE fragment for a filter ('' when None). `tags` is an entry's
    filter_tags list (or a single int). Inlined as a literal so the planner
    estimates selectivity from real statistics, as it would for an app query.
    """
    if tags is None:
        return ""
    if isinstance(tags, (int, np.integer)):
        tags = [tags]
    col = f"{alias}.{config.FILTER_COLUMN}" if alias else config.FILTER_COLUMN
    return f"WHERE {col} @> '{{{','.join(str(int(t)) for t in tags)}}}'::INT[]"


def workload_available(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('fvs_workload') IS NOT NULL")
        if not cur.fetchone()[0]:
            conn.rollback()
            return False
        cur.execute("SELECT EXISTS (SELECT 1 FROM fvs_workload)")
        ok = cur.fetchone()[0]
    conn.rollback()
    return ok


def load_workload(conn, limit: Optional[int] = None, seed: int = config.WORKLOAD_SEED) -> list[dict]:
    """
    Load workload entries ordered by tag. With `limit`, take a stratified
    sample so every (selectivity, correlation) cell is represented.
    """
    with conn.cursor() as cur:
        cur.execute("""
            SELECT tag, query_id, query_vec::text, selectivity, correlation, n_matching,
                   COALESCE(kind, 'single'), COALESCE(filter_tags, ARRAY[tag])
            FROM fvs_workload ORDER BY tag
        """)
        rows = cur.fetchall()
    conn.rollback()

    entries = [{
        "tag": r[0], "query_id": r[1], "vec": parse_pg_vector(r[2]),
        "selectivity": r[3], "correlation": r[4], "n_matching": r[5],
        "kind": r[6], "filter_tags": list(r[7]),
    } for r in rows]

    if limit is None or limit >= len(entries):
        return entries

    # Stratified: round-robin across (kind, selectivity, correlation) cells
    rng = np.random.default_rng(seed)
    cells: dict[tuple, list] = {}
    for e in entries:
        cells.setdefault((e["kind"], e["selectivity"], e["correlation"]), []).append(e)
    for v in cells.values():
        rng.shuffle(v)
    picked, i = [], 0
    keys = sorted(cells)
    while len(picked) < limit:
        for key in keys:
            if i < len(cells[key]) and len(picked) < limit:
                picked.append(cells[key][i])
        i += 1
    return sorted(picked, key=lambda e: e["tag"])


def exact_topk(cur, vec_lit: str, k: int, tags=None) -> set[int]:
    """
    Exact filtered top-K (forced sequential scan, no approximate index).
    The reference for recall. Runs inside the caller's transaction.
    """
    cur.execute("SET LOCAL enable_seqscan = ON")
    cur.execute("SET LOCAL enable_indexscan = OFF")
    cur.execute("SET LOCAL enable_bitmapscan = OFF")
    cur.execute(f"""
        SELECT {config.ID_COLUMN} FROM {config.TABLE_NAME}
        {filter_clause(tags)}
        ORDER BY {config.VECTOR_COLUMN} <=> %s::vector
        LIMIT %s
    """, (vec_lit, k))
    return {r[0] for r in cur.fetchall()}


# ─────────────────────────────────────────────────────────────────────────────
#  fvs_search() OUTCOME
# ─────────────────────────────────────────────────────────────────────────────

FALLBACK_SOURCES = ("seqscan", "prefilter")   # fvs_search() source labels ≠ 'hnsw'


CELL_KEYS = ["kind", "selectivity", "correlation"]   # one workload cell


def summarize_reroute(rows: list[dict]) -> dict:
    """
    Summarise one fvs_search() result set (rows with 'source' and 'reroute').

    reroute_reason:
      'none'                    — every row came from HNSW
      'skip_hnsw'               — budget 0: routed straight to the fallback
      'budget_in_scan'          — in-scan guard fired inside a FETCH
      'budget_between_batches'  — between-batch checkpoint fired
      'exhausted'               — HNSW cursor ran dry first (iterative scan
                                  hit hnsw.max_scan_tuples, or it is off)
    fallback_plan: 'seqscan' | 'prefilter' | None
    """
    fallback = [r for r in rows if r["source"] in FALLBACK_SOURCES]
    reason = next((r["reroute"] for r in fallback if r.get("reroute")), None)
    if reason is None:
        reason = "exhausted" if fallback else "none"
    return {
        "hnsw_rows":      sum(1 for r in rows if r["source"] == "hnsw"),
        "fallback_rows":  len(fallback),
        "fallback_plan":  fallback[0]["source"] if fallback else None,
        "reroute_reason": reason,
        "bailed_out":     reason.startswith("budget"),
    }
