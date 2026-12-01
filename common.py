"""Shared helpers: config, DB connection, and measured query execution.

Every script imports from here, so connection settings, vector formatting and the
"how many pages did this statement touch" logic live in exactly one place.

DB settings can be overridden with environment variables VDUO_DB_HOST, VDUO_DB_PORT,
VDUO_DB_NAME, VDUO_DB_USER, VDUO_DB_PASSWORD (handy for tests).
"""
import os
import time
from pathlib import Path

import numpy as np
import psycopg
import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def artifacts_dir(cfg):
    path = ROOT / cfg["data"]["artifacts_dir"]
    path.mkdir(parents=True, exist_ok=True)
    return path


def connect(cfg, autocommit=False):
    """Open a connection and apply the session-level pgvector settings."""
    db = cfg["db"]
    conn = psycopg.connect(
        host=os.environ.get("VDUO_DB_HOST", db["host"]),
        port=os.environ.get("VDUO_DB_PORT", db["port"]),
        dbname=os.environ.get("VDUO_DB_NAME", db["dbname"]),
        user=os.environ.get("VDUO_DB_USER", db["user"]),
        password=os.environ.get("VDUO_DB_PASSWORD", db["password"]),
        autocommit=autocommit,
    )
    with conn.cursor() as cur:
        cur.execute(f"SET hnsw.ef_search = {int(cfg['search']['ef_search'])}")
    conn.commit()
    return conn


def run_sql_file(conn, path):
    """Execute a whole .sql file (several statements, no parameters)."""
    sql = Path(path).read_text()
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def vec_literal(v):
    """numpy vector -> pgvector text literal '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def run_measured(conn, sql, params=(), stat_gucs=(), setup=()):
    """Run ONE statement in its own transaction and measure it.

    Returns (rows, pages, ms, stats):
      rows   all result rows
      pages  pages accessed by the statement (in-transaction counter difference)
      ms     wall-clock milliseconds for the statement only
      stats  dict of the vduo.* GUCs asked for in stat_gucs, e.g. ("vduo.bailed",)
             These are set by the SQL functions in db/ and are read in the same
             transaction, before commit.
    `setup` is a list of statements (for example "SET LOCAL ...") executed first in the
    same transaction and not measured.
    """
    stats = {}
    with conn.cursor() as cur:
        for stmt in setup:
            cur.execute(stmt)
        cur.execute("SELECT pages_accessed()")
        p0 = cur.fetchone()[0]
        t0 = time.perf_counter()
        cur.execute(sql, params)
        rows = cur.fetchall()
        ms = (time.perf_counter() - t0) * 1000.0
        cur.execute("SELECT pages_accessed()")
        p1 = cur.fetchone()[0]
        for name in stat_gucs:
            cur.execute("SELECT current_setting(%s, true)", (name,))
            stats[name] = cur.fetchone()[0]
    conn.commit()
    return rows, int(p1 - p0), ms, stats


def recall_at_k(found_ids, true_ids, k):
    """Fraction of the k true ids that appear in found_ids."""
    true_set = set(true_ids[:k])
    hits = len(true_set.intersection(found_ids))
    return hits / max(1, len(true_set))
