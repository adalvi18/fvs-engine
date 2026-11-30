"""
Budget Estimator Bridge
========================
Stub module that Aryan's Phase 3 engine uses to consume Pranay's
GBDT/ML budget predictions.

If Pranay exports his trained model as a .pkl (scikit-learn or LightGBM
Pipeline), point --budget-model at it. If he exports it via another
interface (REST API, shared numpy array, etc.), add that adapter here.

This file is INTENTIONALLY thin — Pranay owns the ML logic.
Aryan's code only touches this bridge file.

Integration Contract (DRAFT — agree with Pranay)
─────────────────────────────────────────────────
Input:
  query_vec : np.ndarray of shape (512,) — L2-normalized query embedding
  context   : dict, per query —
                filter_tag  int | None  workload tag (row matches iff
                                        fvs_tags @> ARRAY[filter_tag])
                k           int         rows requested
                conn        psycopg2 connection (for probing; read-only)

Output:
  int — maximum number of LOGICAL 8KB page reads (heap + indexes + TOAST,
        as counted by fvs_pages_read_by_backend()) the HNSW cursor may spend
        before fvs_search() hot-swaps to the fallback scan.

Feature vector = query-vector stats (9, below) + probe_features(context)
(Pranay's selectivity / BFS features). Training rows come from Phase 1:
results/phase1_oracle_baseline.csv (one row per workload tag × planner mode;
the tag's selectivity/correlation are in data/workload.csv).

Suggested training target (to agree): the page count at which staying on
the index stops being worth it, e.g. pages_read of the cheaper non-index
plan (force_seqscan / force_prefilter) for that tag.
"""

import hashlib
import sys
from pathlib import Path
from typing import Optional
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


class GBDTBudgetBridge:
    """
    Drop-in replacement for BudgetEstimator in phase3_bailout/fvs_engine.py.
    Pranay: replace the internals of predict_budget() with your model logic.
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        if model_path and Path(model_path).exists():
            self._load_model(model_path)

    def _load_model(self, path: str):
        """Load Pranay's trained model (sklearn Pipeline or LightGBM Booster)."""
        import pickle
        try:
            with open(path, "rb") as f:
                self.model = pickle.load(f)
            print(f"  ✓ GBDT budget model loaded: {path}")
        except Exception as e:
            print(f"  ⚠  Failed to load model: {e}. Using fallback budget.")

    def probe_features(self, context: Optional[dict]) -> list[float]:
        """
        Pranay: return your probe features here (selectivity estimate, BFS
        edge density per hop, ...). context carries filter_tag, k and a DB
        connection. Must return the same number of floats for every query.
        Empty by default so the 9 query-vector features work on their own.
        """
        return []

    def extract_features(self, query_vec: np.ndarray,
                         context: Optional[dict] = None) -> np.ndarray:
        """
        Feature vector for Pranay's GBDT.
        
        ── Aryan provides (from query embedding) ──
          [0] L2 norm of query vector
          [1] Mean component value
          [2] Std of components
          [3] Min component
          [4] Max component
          [5] 25th percentile
          [6] 75th percentile
          [7] Fraction of components > 0
          [8] Kurtosis proxy (mean of squares)

        ── Pranay adds (from BFS structural probe) ──
          [9+] BFS edge density at each hop
          [9+] Selectivity probe result
          (Pranay: extend this list to match your training features)
        """
        v = query_vec
        return np.array([
            np.linalg.norm(v),
            float(np.mean(v)),
            float(np.std(v)),
            float(np.min(v)),
            float(np.max(v)),
            float(np.percentile(v, 25)),
            float(np.percentile(v, 75)),
            float(np.mean(v > 0)),
            float(np.mean(v ** 2)),
            *self.probe_features(context),
        ]).reshape(1, -1)

    def predict_budget(self, query_vec: np.ndarray, context: Optional[dict] = None) -> int:
        """
        Returns the I/O budget (logical pages) for this query, clamped to
        [config.BUDGET_MIN_PAGES, config.BUDGET_MAX_PAGES].
        """
        if self.model is None:
            return config.DEFAULT_IO_BUDGET_PAGES

        features = self.extract_features(query_vec, context)
        try:
            pred = self.model.predict(features)[0]
            return max(config.BUDGET_MIN_PAGES, min(int(pred), config.BUDGET_MAX_PAGES))
        except Exception as e:
            print(f"  ⚠  GBDT prediction error: {e}. Using default.")
            return config.DEFAULT_IO_BUDGET_PAGES


# ─────────────────────────────────────────────────────────────────────────────
#  MOCK MODEL (for testing without Pranay's model)
# ─────────────────────────────────────────────────────────────────────────────

class MockBudgetModel:
    """
    Realistic mock: returns a budget based on query vector norm + noise.
    Used for integration testing before Pranay's model is ready.
    
    Mimics a GBDT that learned:
    "High-norm queries need more pages; low-norm queries bail out earlier."
    """
    def predict(self, X: np.ndarray) -> np.ndarray:
        # X shape: (1, 9 + probe features)
        norm = X[0, 0]            # L2 norm (~1.0 for unit vectors)
        spread = X[0, 2]          # std of components
        # Deterministic "noise" seeded by the features, so reruns are comparable
        seed = int(hashlib.sha1(np.round(X, 6).tobytes()).hexdigest()[:8], 16)
        noise = np.random.default_rng(seed).uniform(-30, 30)
        budget = int(200 + 150 * norm + 100 * spread + noise)
        return np.array([budget])


def create_mock_model_pkl(output_path: str = "data/gbdt_budget_mock.pkl"):
    """
    Create a mock .pkl model so Phase 3 can be tested end-to-end
    before Pranay delivers the real GBDT.
    """
    import pickle
    out = Path(__file__).parent.parent / output_path
    out.parent.mkdir(parents=True, exist_ok=True)
    mock = MockBudgetModel()
    with open(out, "wb") as f:
        pickle.dump(mock, f)
    print(f"  ✓ Mock budget model saved to {out}")
    print(f"  → Use with: python phase3_bailout/fvs_engine.py --budget-model {out}")


if __name__ == "__main__":
    # Import through the package so pickle records the class as
    # phase3_bailout.budget_bridge.MockBudgetModel, not __main__.MockBudgetModel
    # (which fvs_engine.py could not unpickle).
    from phase3_bailout.budget_bridge import create_mock_model_pkl as _create
    _create()

