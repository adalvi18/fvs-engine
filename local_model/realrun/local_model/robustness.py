"""
Does the GBDT budget model generalise, or does it just memorise the 12 workload cells?
(LOCAL ONLY.) Offline: pages are simulated from the Phase 1 per-plan costs
(train.sim_pages), which matched the real engine within ~2% on the full run.

  python local_model/robustness.py

Tests
  A. Held-out regimes: train on some workload regimes, test on one never seen.
  B. Feature ablations: which evidence carries the model (5-fold grouped CV).
Scored as share of PostgreSQL's regret removed (same definition as Phase 4).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from local_model.probe import FEATURE_NAMES
from local_model.train import choose_threshold, fit, policy, sim_pages

D = pd.read_csv(HERE / "data" / "features.csv")

PLANNER_FEATS = ["n_tags", "k", "log_planner_sel", "log_planner_fallback_cost",
                 "log_planner_chosen_cost", "planner_picks_index"]
SAMPLE_GLOBAL = ["log_sample_sel", "sample_matches", "log_sel_ratio_sample_vs_planner"]
SAMPLE_LOCAL = [f for f in FEATURE_NAMES if f not in PLANNER_FEATS + SAMPLE_GLOBAL]


def score(d: pd.DataFrame, pages: np.ndarray) -> dict:
    best = d["best_pages"].values
    reg = np.clip(pages - best, 0, None).sum()
    ref = np.clip(d["planner_pages"].values - best, 0, None).sum()
    oracle_b = sim_pages(np.array([max(int(x), 600) for x in d["fallback_pages"]]), d)
    return {"n": len(d),
            "planner_regret": ref,
            "model_regret": reg,
            "removed_%": (1 - reg / ref) * 100 if ref else np.nan,
            "pages_vs_planner_%": (pages.sum() / d["planner_pages"].sum() - 1) * 100,
            "perfect_budget_vs_planner_%": (oracle_b.sum() / d["planner_pages"].sum() - 1) * 100,
            "perfect_route_vs_planner_%": (d["best_pages"].sum() / d["planner_pages"].sum() - 1) * 100}


def train_predict(tr: pd.DataFrame, te: pd.DataFrame, feats) -> np.ndarray:
    import local_model.train as T
    saved = T.FEATURE_NAMES
    T.FEATURE_NAMES = feats                    # choose_threshold reads it
    try:
        thr = choose_threshold(tr, tr["query_id"].values)
    finally:
        T.FEATURE_NAMES = saved
    c, r = fit(tr[feats].values, tr["index_loses"].values, np.log(tr["fallback_pages"].values))
    b = policy(c.predict_proba(te[feats].values)[:, 1], r.predict(te[feats].values), thr)
    return sim_pages(b, te)


def heldout():
    tests = {
        "two-tag filters (trained on single-tag only)": D.kind == "conjunction",
        "negative correlation (never seen)":            D.correlation == "negative",
        "positive correlation (never seen)":            D.correlation == "positive",
        "1% selectivity (trained on 10% + 50%)":        D.selectivity == 0.01,
        "50% selectivity (trained on 1% + 10%)":        D.selectivity == 0.50,
    }
    rows = []
    for name, mask in tests.items():
        te, tr = D[mask], D[~mask]
        rows.append({"held out": name, **score(te, train_predict(tr, te, FEATURE_NAMES))})
    return pd.DataFrame(rows).set_index("held out")


def ablations():
    sets = {
        "all features":                              FEATURE_NAMES,
        "planner statistics only (no sample)":       PLANNER_FEATS,
        "planner + sample selectivity (no locality)": PLANNER_FEATS + SAMPLE_GLOBAL,
        "sample locality only":                      ["n_tags", "k"] + SAMPLE_LOCAL,
    }
    rows = []
    for name, feats in sets.items():
        pages = np.zeros(len(D))
        for tr, te in GroupKFold(5).split(D, groups=D.query_id):
            pages[te] = train_predict(D.iloc[tr], D.iloc[te], feats)
        rows.append({"features": name, **score(D, pages)})
    return pd.DataFrame(rows).set_index("features")


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    fmt = lambda v: f"{v:,.1f}"
    cols = ["n", "removed_%", "pages_vs_planner_%", "perfect_budget_vs_planner_%", "perfect_route_vs_planner_%"]
    a = heldout()
    print("\n  A. Held-out regimes (regret removed on the held-out entries only):")
    print(a[cols].to_string(float_format=fmt))
    b = ablations()
    print("\n  B. Feature ablations (5-fold grouped CV, all 600 entries):")
    print(b[cols].to_string(float_format=fmt))
    out = HERE / "results"
    a.round(2).to_csv(out / "robustness_heldout.csv")
    b.round(2).to_csv(out / "robustness_ablation.csv")
