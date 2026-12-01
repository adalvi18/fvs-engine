"""Smoke tests for the SQL layer. Run after `make load index` with:  pytest -q

They check the behaviours the whole project depends on: the page counter moves, the
cursor really is lazy (pages grow batch by batch), the bailout fires and falls back to
an exact answer, and planner settings are restored after each call.
"""
import numpy as np
import pytest

from common import artifacts_dir, connect, load_config, run_measured, vec_literal

K = 10
FILTER_MAX = 10          # 10 percent selectivity


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def conn(cfg):
    c = connect(cfg)
    yield c
    c.close()


@pytest.fixture(scope="module")
def q(cfg):
    vecs = np.load(artifacts_dir(cfg) / "query_vecs.npy")
    return vec_literal(vecs[0])


def test_pages_counter_moves(conn, q):
    rows, pages, ms, _ = run_measured(conn, "SELECT * FROM probe(%s::vector, %s, 50)", (q, FILTER_MAX))
    assert len(rows) == 50
    assert pages > 0


def test_trace_is_lazy_and_monotonic(conn, q):
    rows, _, _, _ = run_measured(
        conn, "SELECT batch_no, rows_fetched, pages FROM trace_search(%s::vector, %s, %s, 50, 400)",
        (q, K, FILTER_MAX))
    pages = [r[2] for r in rows]
    assert len(rows) >= 4
    assert pages == sorted(pages)
    assert pages[-1] > pages[0], "pages must keep growing batch by batch (cursor must be lazy)"


def test_prefilter_is_exact(cfg, conn, q):
    art = artifacts_dir(cfg)
    table = np.load(art / "table_vectors.npy")
    age = np.load(art / "table_age.npy")
    qvec = np.load(art / "query_vecs.npy")[0]
    ok = np.flatnonzero(age < FILTER_MAX)
    d = np.linalg.norm(table[ok] - qvec, axis=1)
    truth = set(ok[np.argsort(d)[:K]].tolist())

    rows, _, _, _ = run_measured(conn, "SELECT item_id FROM prefilter_search(%s::vector, %s, %s)",
                                 (q, K, FILTER_MAX))
    assert set(r[0] for r in rows) == truth


def test_adaptive_no_bailout_with_big_budget(conn, q):
    rows, _, _, st = run_measured(
        conn, "SELECT * FROM adaptive_vector_search(%s::vector, %s, %s, 10000000, 100, 50, 'pages')",
        (q, K, FILTER_MAX), stat_gucs=("vduo.bailed", "vduo.pages"))
    assert len(rows) == K
    assert st["vduo.bailed"] == "f"


def test_adaptive_bails_with_tiny_budget(conn, q):
    rows, _, _, st = run_measured(
        conn, "SELECT * FROM adaptive_vector_search(%s::vector, %s, %s, 1, 100000, 50, 'pages')",
        (q, K, FILTER_MAX), stat_gucs=("vduo.bailed", "vduo.pages_at_bailout"))
    assert len(rows) == K
    assert st["vduo.bailed"] == "t"
    assert int(st["vduo.pages_at_bailout"]) > 0


def test_rows_budget_unit(conn, q):
    _, _, _, st = run_measured(
        conn, "SELECT * FROM adaptive_vector_search(%s::vector, %s, %s, 20, 100000, 50, 'rows')",
        (q, K, FILTER_MAX), stat_gucs=("vduo.bailed",))
    assert st["vduo.bailed"] == "t"


def test_planner_settings_restored(conn, q):
    run_measured(conn, "SELECT * FROM adaptive_vector_search(%s::vector, %s, %s, 1, 100000, 50, 'pages')",
                 (q, K, FILTER_MAX))
    with conn.cursor() as cur:
        for name in ("enable_seqscan", "enable_sort", "enable_indexscan"):
            cur.execute(f"SHOW {name}")
            assert cur.fetchone()[0] == "on", name
    conn.commit()
