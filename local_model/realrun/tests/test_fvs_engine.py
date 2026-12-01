"""
Test Suite — FVS Execution Engine
===================================
Unit and integration tests covering:
  - Config loading
  - Vector utilities (literal formatting, recall computation)
  - Oracle planner mode flag logic
  - Budget estimator (mock model)
  - PL/pgSQL function interface (requires live DB)
  - Phase 1→3 CSV schema validation

Run all tests:
  pytest tests/ -v

Run only unit tests (no DB required):
  pytest tests/ -v -m "not requires_db"

Run only DB integration tests:
  pytest tests/ -v -m requires_db
"""

import sys
import os
import pickle
import tempfile
from pathlib import Path

import pytest
import numpy as np

# ── Add parent package to path ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config


# ─────────────────────────────────────────────────────────────────────────────
#  FIXTURES
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def unit_vec():
    """Random unit vector of the configured dimensionality."""
    v = np.random.randn(config.VECTOR_DIM).astype(np.float32)
    v /= np.linalg.norm(v)
    return v


@pytest.fixture
def db_conn():
    """Live psycopg2 connection. Skipped if DB is unreachable."""
    try:
        import psycopg2
        conn = psycopg2.connect(**config.DB_CONFIG)
        conn.autocommit = False
        yield conn
        conn.rollback()
        conn.close()
    except Exception as e:
        pytest.skip(f"DB not available: {e}")


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_vector_dim_positive(self):
        assert config.VECTOR_DIM > 0

    def test_default_k_positive(self):
        assert config.DEFAULT_K > 0

    def test_fetch_batch_size_positive(self):
        assert config.FETCH_BATCH_SIZE > 0

    def test_oracle_force_modes_complete(self):
        """All three planner modes must be present."""
        assert "normal" in config.ORACLE_FORCE_MODES
        assert "force_index" in config.ORACLE_FORCE_MODES
        assert "force_seqscan" in config.ORACLE_FORCE_MODES

    def test_db_config_has_required_keys(self):
        for key in ("host", "port", "dbname", "user"):
            assert key in config.DB_CONFIG, f"Missing DB_CONFIG key: {key}"


# ─────────────────────────────────────────────────────────────────────────────
#  VECTOR UTILITY TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestVectorUtils:
    def _vec_to_pg_literal(self, v: np.ndarray) -> str:
        return "[" + ",".join(f"{x:.6f}" for x in v) + "]"

    def test_literal_starts_with_bracket(self, unit_vec):
        lit = self._vec_to_pg_literal(unit_vec)
        assert lit.startswith("[")
        assert lit.endswith("]")

    def test_literal_has_correct_element_count(self, unit_vec):
        lit = self._vec_to_pg_literal(unit_vec)
        inner = lit[1:-1]
        parts = inner.split(",")
        assert len(parts) == config.VECTOR_DIM

    def test_literal_values_are_floats(self, unit_vec):
        lit = self._vec_to_pg_literal(unit_vec)
        inner = lit[1:-1]
        for part in inner.split(","):
            float(part)   # must not raise

    def test_unit_norm(self, unit_vec):
        assert abs(np.linalg.norm(unit_vec) - 1.0) < 1e-5

    def test_recall_perfect(self):
        from phase1_oracle.oracle_baseline import compute_recall
        ids  = [1, 2, 3, 4, 5]
        gt   = {1, 2, 3, 4, 5}
        assert compute_recall(ids, gt) == pytest.approx(1.0)

    def test_recall_zero(self):
        from phase1_oracle.oracle_baseline import compute_recall
        ids = [6, 7, 8]
        gt  = {1, 2, 3}
        assert compute_recall(ids, gt) == pytest.approx(0.0)

    def test_recall_partial(self):
        from phase1_oracle.oracle_baseline import compute_recall
        ids = [1, 2, 3, 99, 100]
        gt  = {1, 2, 3, 4, 5}
        assert compute_recall(ids, gt) == pytest.approx(3 / 5)

    def test_recall_empty_ground_truth(self):
        from phase1_oracle.oracle_baseline import compute_recall
        assert compute_recall([1, 2], set()) == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
#  PLANNER MODE TESTS (no DB needed — just SQL string logic)
# ─────────────────────────────────────────────────────────────────────────────

class TestPlannerMode:
    """
    Validate that set_planner_mode() generates the right SQL strings.
    We mock the cursor and capture what gets executed.
    """

    def _capture_executions(self, mode: str) -> list[str]:
        from phase1_oracle.oracle_baseline import set_planner_mode
        executed = []

        class MockCursor:
            def execute(self, sql, params=None):
                executed.append(sql.strip())

        set_planner_mode(MockCursor(), mode)
        return executed

    def test_normal_mode_enables_all(self):
        stmts = self._capture_executions("normal")
        assert any("enable_seqscan" in s and "ON" in s for s in stmts)
        assert any("enable_indexscan" in s and "ON" in s for s in stmts)
        assert any("enable_bitmapscan" in s and "ON" in s for s in stmts)

    def test_force_index_disables_seqscan(self):
        stmts = self._capture_executions("force_index")
        assert any("enable_seqscan" in s and "OFF" in s for s in stmts)
        assert any("enable_indexscan" in s and "ON" in s for s in stmts)

    def test_force_seqscan_disables_index(self):
        stmts = self._capture_executions("force_seqscan")
        assert any("enable_indexscan" in s and "OFF" in s for s in stmts)
        assert any("enable_bitmapscan" in s and "OFF" in s for s in stmts)

    def test_unknown_mode_raises(self):
        from phase1_oracle.oracle_baseline import set_planner_mode

        class MockCursor:
            def execute(self, sql, params=None):
                pass

        with pytest.raises(ValueError, match="Unknown planner mode"):
            set_planner_mode(MockCursor(), "bad_mode")


# ─────────────────────────────────────────────────────────────────────────────
#  BUDGET ESTIMATOR TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestBudgetEstimator:
    def test_default_budget_no_model(self, unit_vec):
        from phase3_bailout.fvs_engine import BudgetEstimator
        est = BudgetEstimator(model_path=None)
        budget = est.predict_budget(unit_vec)
        assert budget == config.DEFAULT_IO_BUDGET_PAGES

    def test_budget_clamped_to_sane_range(self, unit_vec):
        from phase3_bailout.fvs_engine import BudgetEstimator

        class WildModel:
            def predict(self, X):
                return np.array([999_999])

        est = BudgetEstimator()
        est.model = WildModel()
        budget = est.predict_budget(unit_vec)
        assert budget <= config.BUDGET_MAX_PAGES

    def test_budget_clamped_minimum(self, unit_vec):
        from phase3_bailout.fvs_engine import BudgetEstimator

        class TinyModel:
            def predict(self, X):
                return np.array([-100])

        est = BudgetEstimator()
        est.model = TinyModel()
        budget = est.predict_budget(unit_vec)
        assert budget == 0, "below one HNSW descent must map to 0 (skip HNSW)"

    def test_clamp_budget_threshold(self):
        from phase3_bailout.budget_bridge import clamp_budget
        assert clamp_budget(config.SKIP_HNSW_BELOW_PAGES - 1) == 0
        assert clamp_budget(config.SKIP_HNSW_BELOW_PAGES) == config.SKIP_HNSW_BELOW_PAGES
        assert clamp_budget(10**9) == config.BUDGET_MAX_PAGES

    def test_mock_model_pkl_loadable(self, tmp_path, unit_vec):
        """Create the mock model, save it, reload it, and predict."""
        from phase3_bailout.budget_bridge import MockBudgetModel, GBDTBudgetBridge
        mock = MockBudgetModel()
        pkl_path = tmp_path / "mock_budget.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(mock, f)

        bridge = GBDTBudgetBridge(model_path=str(pkl_path))
        budget = bridge.predict_budget(unit_vec)
        assert isinstance(budget, int)
        assert config.SKIP_HNSW_BELOW_PAGES <= budget <= config.BUDGET_MAX_PAGES

    def test_mock_model_deterministic(self, unit_vec):
        from phase3_bailout.budget_bridge import MockBudgetModel, GBDTBudgetBridge
        bridge = GBDTBudgetBridge()
        bridge.model = MockBudgetModel()
        assert bridge.predict_budget(unit_vec) == bridge.predict_budget(unit_vec)

    def test_engine_estimator_uses_bridge_features(self, unit_vec):
        """Phase 3 must build the same features as the bridge (one contract)."""
        from phase3_bailout.fvs_engine import BudgetEstimator
        from phase3_bailout.budget_bridge import GBDTBudgetBridge
        seen = {}

        class Spy:
            def predict(self, X):
                seen["shape"] = X.shape
                return np.array([1234])

        est = BudgetEstimator()
        est.model = Spy()
        assert est.predict_budget(unit_vec, {"tag": 1, "filter_tags": [1], "k": 10}) == 1234
        assert seen["shape"] == GBDTBudgetBridge().extract_features(unit_vec).shape

    def test_gbdt_bridge_feature_extraction_shape(self, unit_vec):
        from phase3_bailout.budget_bridge import GBDTBudgetBridge
        bridge = GBDTBudgetBridge()
        features = bridge.extract_features(unit_vec)
        assert features.shape == (1, 9)
        assert not np.any(np.isnan(features))


# ─────────────────────────────────────────────────────────────────────────────
#  SYNTHETIC DATA TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestSyntheticData:
    def test_gen_records_count(self):
        from phase1_oracle.load_dataset import gen_synthetic_records
        recs = gen_synthetic_records(100, config.VECTOR_DIM)
        assert len(recs) == 100

    def test_gen_records_embedding_dim(self):
        from phase1_oracle.load_dataset import gen_synthetic_records
        recs = gen_synthetic_records(10, config.VECTOR_DIM)
        for r in recs:
            assert r["embedding"].shape == (config.VECTOR_DIM,)

    def test_gen_records_unit_norm(self):
        from phase1_oracle.load_dataset import gen_synthetic_records
        recs = gen_synthetic_records(10, config.VECTOR_DIM)
        for r in recs:
            norm = np.linalg.norm(r["embedding"])
            assert abs(norm - 1.0) < 1e-5, f"Embedding not unit-normalized: norm={norm}"

    def test_gen_records_valid_category(self):
        from phase1_oracle.load_dataset import gen_synthetic_records, SAMPLE_CATEGORIES
        recs = gen_synthetic_records(50, config.VECTOR_DIM)
        for r in recs:
            assert r["category"] in SAMPLE_CATEGORIES

    def test_gen_records_valid_split(self):
        from phase1_oracle.load_dataset import gen_synthetic_records, SAMPLE_SPLITS
        recs = gen_synthetic_records(50, config.VECTOR_DIM)
        for r in recs:
            assert r["split"] in SAMPLE_SPLITS


# ─────────────────────────────────────────────────────────────────────────────
#  DATABASE INTEGRATION TESTS (requires live PostgreSQL + pgvector)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.requires_db
class TestDatabaseIntegration:
    def test_db_connection(self, db_conn):
        """Basic connectivity check."""
        with db_conn.cursor() as cur:
            cur.execute("SELECT 1")
            assert cur.fetchone()[0] == 1

    def test_pgvector_extension(self, db_conn):
        """pgvector must be installed."""
        with db_conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FROM pg_extension WHERE extname = 'vector'
            """)
            assert cur.fetchone()[0] == 1, "pgvector extension not installed"

    def test_pg_buffercache_extension(self, db_conn):
        """pg_buffercache must be installed."""
        with db_conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FROM pg_extension WHERE extname = 'pg_buffercache'
            """)
            assert cur.fetchone()[0] == 1, "pg_buffercache extension not installed"

    def test_pathvqa_table_exists(self, db_conn):
        """pathvqa table must exist."""
        with db_conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FROM information_schema.tables
                WHERE table_name = %s
            """, (config.TABLE_NAME,))
            assert cur.fetchone()[0] == 1, f"Table {config.TABLE_NAME!r} not found"

    def test_hnsw_index_exists(self, db_conn):
        """HNSW index must be present."""
        with db_conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FROM pg_indexes
                WHERE indexname = %s
            """, (config.INDEX_NAME,))
            assert cur.fetchone()[0] == 1, f"Index {config.INDEX_NAME!r} not found"

    def test_fvs_pages_read_by_backend_callable(self, db_conn):
        """Helper function must exist and return an integer."""
        with db_conn.cursor() as cur:
            cur.execute("SELECT fvs_pages_read_by_backend()")
            result = cur.fetchone()[0]
            assert isinstance(result, int)
            assert result >= 0

    def test_fvs_search_function_exists(self, db_conn):
        """fvs_search() function must be deployed."""
        with db_conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FROM pg_proc
                WHERE proname = 'fvs_search'
            """)
            assert cur.fetchone()[0] >= 1, "fvs_search() function not deployed"

    def test_fvs_search_returns_rows(self, db_conn, unit_vec):
        """fvs_search() must return up to K rows without crashing."""
        from phase1_oracle.oracle_baseline import vec_to_pg_literal
        lit = vec_to_pg_literal(unit_vec)
        with db_conn.cursor() as cur:
            cur.execute("""
                SELECT rank, id, source
                FROM fvs_search(%s::vector, 5, 1000, 50)
            """, (lit,))
            rows = cur.fetchall()
        # May return 0 if table is empty; should not error
        assert isinstance(rows, list)
        db_conn.rollback()

    def test_fvs_search_rank_sequence(self, db_conn, unit_vec):
        """Returned ranks must be sequential starting from 1."""
        from phase1_oracle.oracle_baseline import vec_to_pg_literal
        lit = vec_to_pg_literal(unit_vec)
        with db_conn.cursor() as cur:
            cur.execute("""
                SELECT rank FROM fvs_search(%s::vector, 5, 1000, 50)
                ORDER BY rank
            """, (lit,))
            ranks = [r[0] for r in cur.fetchall()]
        db_conn.rollback()
        if ranks:
            assert ranks[0] == 1
            assert ranks == list(range(1, len(ranks) + 1))

    def test_fvs_search_source_valid(self, db_conn, unit_vec):
        """Source column must only contain 'hnsw' or a fallback plan label."""
        from phase1_oracle.oracle_baseline import vec_to_pg_literal
        lit = vec_to_pg_literal(unit_vec)
        with db_conn.cursor() as cur:
            cur.execute("""
                SELECT source FROM fvs_search(%s::vector, 5, 1000, 50)
            """, (lit,))
            sources = {r[0] for r in cur.fetchall()}
        db_conn.rollback()
        assert sources <= {"hnsw", "seqscan", "prefilter"}

    def test_cursor_plan_uses_hnsw_index(self, db_conn, unit_vec):
        """The fvs_search() cursor (no LIMIT) must still walk the HNSW index."""
        from phase1_oracle.oracle_baseline import vec_to_pg_literal
        with db_conn.cursor() as cur:
            cur.execute("SELECT * FROM fvs_cursor_plan(%s::vector)",
                        (vec_to_pg_literal(unit_vec),))
            plan = "\n".join(r[0] for r in cur.fetchall())
        db_conn.rollback()
        assert f"Index Scan using {config.INDEX_NAME}" in plan, plan

    def test_page_counter_increases_on_query(self, db_conn, unit_vec):
        """fvs_pages_read_by_backend() must count pages this session reads."""
        from phase1_oracle.oracle_baseline import vec_to_pg_literal
        with db_conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM pathvqa")
            if cur.fetchone()[0] == 0:
                db_conn.rollback()
                pytest.skip("pathvqa is empty")
            cur.execute("SELECT fvs_pages_read_by_backend()")
            before = cur.fetchone()[0]
            cur.execute("""
                SELECT id FROM pathvqa ORDER BY embedding <=> %s::vector LIMIT 10
            """, (vec_to_pg_literal(unit_vec),))
            cur.fetchall()
            cur.execute("SELECT fvs_pages_read_by_backend()")
            after = cur.fetchone()[0]
        db_conn.rollback()
        assert after > before

    def test_forced_bailout_no_duplicates(self, db_conn, unit_vec):
        """With a 1-page budget the engine must bail out, and the seqscan
        fallback must not re-return rows the HNSW phase already emitted."""
        from phase1_oracle.oracle_baseline import vec_to_pg_literal
        with db_conn.cursor() as cur:
            cur.execute("""
                SELECT id, source FROM fvs_search(%s::vector, 10, 1, 2)
            """, (vec_to_pg_literal(unit_vec),))
            rows = cur.fetchall()
        db_conn.rollback()
        if not rows:
            pytest.skip("pathvqa is empty")
        ids = [r[0] for r in rows]
        assert len(ids) == len(set(ids)), "duplicate ids returned"
        assert any(r[1] in ("seqscan", "prefilter") for r in rows), "budget=1 should force a bailout"

    def test_planner_mode_force_index(self, db_conn):
        """SET enable_seqscan = OFF must persist within the session."""
        from phase1_oracle.oracle_baseline import set_planner_mode
        with db_conn.cursor() as cur:
            set_planner_mode(cur, "force_index")
            cur.execute("SHOW enable_seqscan")
            val = cur.fetchone()[0]
        db_conn.rollback()
        assert val.lower() == "off"

    def test_planner_mode_force_seqscan(self, db_conn):
        """SET enable_indexscan = OFF must persist within the session."""
        from phase1_oracle.oracle_baseline import set_planner_mode
        with db_conn.cursor() as cur:
            set_planner_mode(cur, "force_seqscan")
            cur.execute("SHOW enable_indexscan")
            val = cur.fetchone()[0]
        db_conn.rollback()
        assert val.lower() == "off"



# ─────────────────────────────────────────────────────────────────────────────
#  FILTERED WORKLOAD — sampling (no DB)
# ─────────────────────────────────────────────────────────────────────────────

class TestWorkloadSampling:
    def _setup(self):
        rng = np.random.default_rng(0)
        N = 3000
        dist_sorted = np.sort(rng.uniform(0, 2, N))
        order = np.arange(N)            # row i is the i-th nearest
        return rng, order, dist_sorted, N

    def test_counts_and_uniqueness(self):
        from phase1_oracle.generate_workload import sample_matching_rows
        rng, order, d, N = self._setup()
        for corr in ("positive", "none", "negative"):
            idx = sample_matching_rows(rng, order, d, 300, corr)
            assert len(idx) == 300 and len(set(idx.tolist())) == 300

    def test_correlation_direction(self):
        """positive → matches near the query; negative → far from it."""
        from phase1_oracle.generate_workload import sample_matching_rows
        rng, order, d, N = self._setup()
        pos = sample_matching_rows(rng, order, d, 30, "positive").mean()
        non = sample_matching_rows(rng, order, d, 30, "none").mean()
        neg = sample_matching_rows(rng, order, d, 30, "negative").mean()
        assert pos < non < neg

    def test_summarize_reroute(self):
        from utils.workload import summarize_reroute
        hnsw = {"source": "hnsw", "reroute": None}
        assert summarize_reroute([hnsw] * 10)["reroute_reason"] == "none"
        out = summarize_reroute([hnsw, {"source": "prefilter", "reroute": "budget_in_scan"}])
        assert out == {"hnsw_rows": 1, "fallback_rows": 1, "fallback_plan": "prefilter",
                       "reroute_reason": "budget_in_scan", "bailed_out": True}
        out = summarize_reroute([{"source": "seqscan", "reroute": "exhausted"}])
        assert out["reroute_reason"] == "exhausted" and not out["bailed_out"]


# ─────────────────────────────────────────────────────────────────────────────
#  FILTERED WORKLOAD — live DB
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def workload_entry(db_conn):
    from utils.workload import workload_available, load_workload
    if not workload_available(db_conn):
        pytest.skip("no filtered workload (run generate_workload.py)")
    all_e = [e for e in load_workload(db_conn) if e["kind"] == "single"]
    entries = [e for e in all_e
               if e["selectivity"] == min(x["selectivity"] for x in all_e)
               and e["correlation"] == "negative"]
    return entries[0]


@pytest.fixture
def conj_entry(db_conn):
    """A hard-to-estimate (two-tag conjunction) entry, negative correlation."""
    from utils.workload import workload_available, load_workload
    if not workload_available(db_conn):
        pytest.skip("no filtered workload (run generate_workload.py)")
    entries = [e for e in load_workload(db_conn)
               if e["kind"] == "conjunction" and e["correlation"] == "negative"]
    if not entries:
        pytest.skip("no conjunction entries (generate_workload.py without --no-conjunction)")
    return entries[0]


class TestFilteredSearch:
    def test_filtered_cursor_plan_uses_hnsw(self, db_conn, workload_entry):
        """Filtered cursor must still be the HNSW index (not GIN bitmap + sort)."""
        from utils.workload import vec_to_pg_literal, apply_hnsw_settings
        with db_conn.cursor() as cur:
            apply_hnsw_settings(cur)
            cur.execute("SELECT * FROM fvs_cursor_plan(%s::vector, %s)",
                        (vec_to_pg_literal(workload_entry["vec"]), workload_entry["filter_tags"]))
            plan = "\n".join(r[0] for r in cur.fetchall())
        db_conn.rollback()
        assert f"Index Scan using {config.INDEX_NAME}" in plan, plan

    def test_filtered_results_satisfy_filter_and_are_unique(self, db_conn, workload_entry):
        from utils.workload import vec_to_pg_literal, apply_hnsw_settings
        tag = workload_entry["filter_tags"]
        with db_conn.cursor() as cur:
            apply_hnsw_settings(cur)
            cur.execute("SELECT id, source FROM fvs_search(%s::vector, 10, 1, 2, %s)",
                        (vec_to_pg_literal(workload_entry["vec"]), tag))
            rows = cur.fetchall()
            ids = [r[0] for r in rows]
            cur.execute("SELECT count(*) FROM pathvqa WHERE id = ANY(%s) AND fvs_tags @> %s::INT[]",
                        (ids, tag))
            matching = cur.fetchone()[0]
        db_conn.rollback()
        assert len(ids) == 10
        assert len(set(ids)) == 10, "duplicate ids"
        assert matching == 10, "returned rows that fail the filter"

    def test_fallback_runs_when_cursor_exhausted(self, db_conn, workload_entry):
        """With iterative scan off, a selective filter runs the HNSW cursor dry;
        the fallback must still return K rows."""
        from utils.workload import vec_to_pg_literal
        with db_conn.cursor() as cur:
            cur.execute("SET LOCAL hnsw.iterative_scan = off")
            cur.execute("SELECT source FROM fvs_search(%s::vector, 10, 1000000, 2, %s)",
                        (vec_to_pg_literal(workload_entry["vec"]), workload_entry["filter_tags"]))
            sources = [r[0] for r in cur.fetchall()]
        db_conn.rollback()
        assert len(sources) == 10
        assert set(sources) & {"seqscan", "prefilter"}


# ─────────────────────────────────────────────────────────────────────────────
#  IN-SCAN BUDGET GUARD (fvs_guard_filter)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.requires_db
class TestInScanGuard:
    BUDGET = 2000

    def _run(self, db_conn, entry, guard):
        from utils.workload import vec_to_pg_literal, apply_hnsw_settings, summarize_reroute
        import psycopg2.extras
        with db_conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            apply_hnsw_settings(cur)
            cur.execute("""SELECT id, source, pages_at_fetch, reroute
                           FROM fvs_search(%s::vector, 10, %s, 2, %s, %s)""",
                        (vec_to_pg_literal(entry["vec"]), self.BUDGET, entry["filter_tags"], guard))
            rows = cur.fetchall()
        db_conn.rollback()
        return rows, summarize_reroute(rows)

    def test_guard_is_first_filter_in_plan(self, db_conn, workload_entry):
        """Guard must be evaluated BEFORE the tag filter, or it never runs on
        the rejected tuples that cause the thrash."""
        from utils.workload import vec_to_pg_literal, apply_hnsw_settings
        with db_conn.cursor() as cur:
            apply_hnsw_settings(cur)
            cur.execute("SELECT * FROM fvs_cursor_plan(%s::vector, %s, TRUE)",
                        (vec_to_pg_literal(workload_entry["vec"]), workload_entry["filter_tags"]))
            plan = "\n".join(r[0] for r in cur.fetchall())
        db_conn.rollback()
        filt = next(l for l in plan.splitlines() if "Filter:" in l)
        # Inlined (no per-tuple function call) and budget test before the tag test
        assert "fvs_guard_filter" not in filt, "guard was not inlined:\n" + plan
        assert filt.index("pg_stat_get_xact_blocks_fetched") < filt.index("fvs_tags"), plan

    def test_guard_fires_inside_scan(self, db_conn, workload_entry):
        rows, out = self._run(db_conn, workload_entry, guard=True)
        assert out["reroute_reason"] == "budget_in_scan"
        hnsw_pages = max((r["pages_at_fetch"] for r in rows if r["source"] == "hnsw"), default=0)
        assert hnsw_pages <= self.BUDGET * 2, "HNSW phase ran far past the budget"

    def test_guard_results_correct(self, db_conn, workload_entry):
        rows, _ = self._run(db_conn, workload_entry, guard=True)
        ids = [r["id"] for r in rows]
        with db_conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM pathvqa WHERE id = ANY(%s) AND fvs_tags @> %s::INT[]",
                        (ids, workload_entry["filter_tags"]))
            matching = cur.fetchone()[0]
        db_conn.rollback()
        assert len(ids) == 10 and len(set(ids)) == 10 and matching == 10

    def test_guard_reduces_pages(self, db_conn, workload_entry):
        """Worst-case query: in-scan guard must read fewer pages than
        between-batch checks alone."""
        rows_on, _ = self._run(db_conn, workload_entry, guard=True)
        rows_off, out_off = self._run(db_conn, workload_entry, guard=False)
        assert out_off["reroute_reason"] != "budget_in_scan"
        assert max(r["pages_at_fetch"] for r in rows_on) < max(r["pages_at_fetch"] for r in rows_off)


@pytest.mark.requires_db
class TestSkipHnswRoute:
    def test_zero_budget_skips_hnsw(self, db_conn, workload_entry):
        """Budget 0 → no HNSW rows, K correct fallback rows, reroute 'skip_hnsw',
        and fewer pages than trying HNSW with a tiny budget."""
        from utils.workload import vec_to_pg_literal, apply_hnsw_settings, summarize_reroute
        import psycopg2.extras
        lit, tag = vec_to_pg_literal(workload_entry["vec"]), workload_entry["filter_tags"]
        res = {}
        for budget in (0, 1):
            with db_conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                apply_hnsw_settings(cur)
                cur.execute("SELECT id, source, pages_at_fetch, reroute FROM fvs_search(%s::vector, 10, %s, 2, %s)",
                            (lit, budget, tag))
                res[budget] = cur.fetchall()
            db_conn.rollback()
        rows = res[0]
        out = summarize_reroute(rows)
        assert len(rows) == 10 and len({r["id"] for r in rows}) == 10
        assert out["hnsw_rows"] == 0
        assert out["reroute_reason"] == "skip_hnsw" and not out["bailed_out"]
        assert max(r["pages_at_fetch"] for r in rows) < max(r["pages_at_fetch"] for r in res[1])


@pytest.mark.requires_db
class TestConjunctionWorkload:
    """The hard-to-estimate workload must actually fool the planner."""

    def test_filter_tags_shape(self, conj_entry):
        assert len(conj_entry["filter_tags"]) == 2

    def test_overlap_is_the_match_set(self, db_conn, conj_entry):
        a, b = conj_entry["filter_tags"]
        with db_conn.cursor() as cur:
            cur.execute("""SELECT count(*) FILTER (WHERE fvs_tags @> ARRAY[%s]),
                                  count(*) FILTER (WHERE fvs_tags @> ARRAY[%s]),
                                  count(*) FILTER (WHERE fvs_tags @> ARRAY[%s, %s]),
                                  count(*) FROM pathvqa""", (a, b, a, b))
            na, nb, nab, n = cur.fetchone()
        db_conn.rollback()
        assert nab == conj_entry["n_matching"]
        assert abs(na / n - config.WORKLOAD_CONJ_TAG_FREQ) < 0.01
        assert abs(nb / n - config.WORKLOAD_CONJ_TAG_FREQ) < 0.01

    def test_planner_overestimates_and_picks_hnsw(self, db_conn, conj_entry):
        """Planner estimate must be several times the true match count, and its
        own plan must be the HNSW index (the trap the engine is meant to fix)."""
        from utils.workload import vec_to_pg_literal, filter_clause, apply_hnsw_settings
        with db_conn.cursor() as cur:
            apply_hnsw_settings(cur)
            cur.execute(f"""EXPLAIN (FORMAT JSON) SELECT id FROM pathvqa
                            {filter_clause(conj_entry["filter_tags"])}
                            ORDER BY embedding <=> %s::vector LIMIT 10""",
                        (vec_to_pg_literal(conj_entry["vec"]),))
            plan = cur.fetchone()[0][0]["Plan"]
        db_conn.rollback()
        scan = plan["Plans"][0]
        assert scan.get("Index Name") == config.INDEX_NAME, scan
        assert scan["Plan Rows"] > 3 * conj_entry["n_matching"], scan["Plan Rows"]

    def test_engine_guard_bails_and_stays_correct(self, db_conn, conj_entry):
        from utils.workload import vec_to_pg_literal, apply_hnsw_settings, summarize_reroute
        import psycopg2.extras
        with db_conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            apply_hnsw_settings(cur)
            cur.execute("SELECT id, source, reroute FROM fvs_search(%s::vector, 10, 2000, 2, %s)",
                        (vec_to_pg_literal(conj_entry["vec"]), conj_entry["filter_tags"]))
            rows = cur.fetchall()
            ids = [r["id"] for r in rows]
            cur.execute("SELECT count(*) AS n FROM pathvqa WHERE id = ANY(%s) AND fvs_tags @> %s::INT[]",
                        (ids, conj_entry["filter_tags"]))
            matching = cur.fetchone()["n"]
        db_conn.rollback()
        assert summarize_reroute(rows)["reroute_reason"] == "budget_in_scan"
        assert len(ids) == 10 and len(set(ids)) == 10 and matching == 10


@pytest.mark.requires_db
class TestNewBaselines:
    def test_pgvector_cap_mode_overrides_config(self, db_conn):
        """pgv_cap mode must win over apply_hnsw_settings (it runs after it)."""
        from phase1_oracle.oracle_baseline import set_planner_mode
        from utils.workload import apply_hnsw_settings
        with db_conn.cursor() as cur:
            apply_hnsw_settings(cur, local=False)
            set_planner_mode(cur, "pgv_cap2000")
            cur.execute("SHOW hnsw.max_scan_tuples")
            cap = cur.fetchone()[0]
            cur.execute("SHOW enable_indexscan")
            idx = cur.fetchone()[0]
        db_conn.rollback()
        assert cap == "2000" and idx == "on"

    def test_planner_estimate_budget(self, db_conn, workload_entry):
        from phase3_bailout.fvs_engine import PlannerEstimateBudgetEstimator
        est = PlannerEstimateBudgetEstimator()
        b = est.predict_budget(workload_entry["vec"], {"filter_tags": workload_entry["filter_tags"],
                                                       "k": 10, "conn": db_conn})
        assert isinstance(b, int) and est.last_cost > 0
        assert b == 0 or b >= config.SKIP_HNSW_BELOW_PAGES
