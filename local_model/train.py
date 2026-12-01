"""
Train the GBDT budget model (LOCAL ONLY).

  python local_model/train.py [--rebuild-sample] [--sample-pct 10]

Labels (Phase 1, results/phase1_oracle_baseline.csv), per workload entry:
  fallback_pages = min(force_seqscan, force_prefilter)   -> regression target (log)
  index_loses    = force_index pages > fallback_pages    -> classification target

Policy (what predict_budget returns):
  P(index loses) >= threshold  -> 0  (skip HNSW; engine runs the fallback)
  otherwise                     -> predicted fallback cost (ski-rental budget)

Evaluation is honest out-of-fold: 5-fold GroupKFold by query vector, so every
entry's budget comes from a model that never saw that query vector. The
threshold is chosen INSIDE each training fold (inner CV), never on test data.

Outputs (local_model/):
  data/features.csv         features + labels + probe cost per entry
  results/oof_budgets.csv   out-of-fold predictions and budgets
  data/gbdt_budget.pkl      final model trained on all entries (for inference)
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import config
from utils.workload import load_workload
from local_model.probe import FEATURE_NAMES, SAMPLE_PATH, Probe, build_sample, load_sample

CLF = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
REG = dict(CLF)
THRESHOLDS = np.round(np.arange(0.2, 0.85, 0.05), 2)


def labels() -> pd.DataFrame:
    o = pd.read_csv(ROOT / config.ORACLE_RESULTS_CSV)
    p = o.pivot_table(index="tag", columns="mode", values="pages_read", aggfunc="mean")
    y = pd.DataFrame({
        "index_pages":    p["force_index"],
        "fallback_pages": p[["force_seqscan", "force_prefilter"]].min(axis=1),
        "planner_pages":  p["normal"],
    })
    y["best_pages"] = p[["force_index", "force_seqscan", "force_prefilter"]].min(axis=1)
    y["index_loses"] = (y["index_pages"] > y["fallback_pages"]).astype(int)
    return y


def build_features(conn, k: int) -> pd.DataFrame:
    probe = Probe(load_sample())
    rows = []
    for e in load_workload(conn):
        ctx = {"tag": e["tag"], "filter_tags": e["filter_tags"], "k": k, "conn": conn}
        f = probe.features(e["vec"], ctx)
        rows.append({"tag": e["tag"], "query_id": e["query_id"], "kind": e["kind"],
                     "selectivity": e["selectivity"], "correlation": e["correlation"],
                     **dict(zip(FEATURE_NAMES, f)),
                     "probe_ms": probe.last_ms, "probe_pages": probe.last_pages})
    return pd.DataFrame(rows)


def policy(p_lose, fb_pred_log, thr):
    from phase3_bailout.budget_bridge import clamp_budget
    return np.array([0 if p >= thr else clamp_budget(np.exp(r)) for p, r in zip(p_lose, fb_pred_log)])


def sim_pages(budget, d):
    """Pages the engine would read under a budget, from Phase 1 costs (for threshold tuning
    only). Index finishes under budget -> index pages; else budget + fallback; 0 -> fallback."""
    idx, fb = d["index_pages"].values, d["fallback_pages"].values
    return np.where(budget == 0, fb, np.where(idx <= budget, idx, budget + fb))


def fit(X, y_cls, y_reg):
    c = LGBMClassifier(**CLF).fit(X, y_cls)
    r = LGBMRegressor(**REG).fit(X, y_reg)
    return c, r


def choose_threshold(d: pd.DataFrame, groups) -> float:
    """Inner 4-fold CV on the training fold: the threshold minimising simulated pages."""
    X = d[FEATURE_NAMES].values
    p, r = np.zeros(len(d)), np.zeros(len(d))
    for tr, te in GroupKFold(4).split(X, groups=groups):
        c, m = fit(X[tr], d["index_loses"].values[tr], np.log(d["fallback_pages"].values[tr]))
        p[te], r[te] = c.predict_proba(X[te])[:, 1], m.predict(X[te])
    cost = {t: sim_pages(policy(p, r, t), d).sum() for t in THRESHOLDS}
    return min(cost, key=cost.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-sample", action="store_true")
    ap.add_argument("--sample-pct", type=float, default=10.0)
    ap.add_argument("--k", type=int, default=config.DEFAULT_K)
    ap.add_argument("--reuse-features", action="store_true")
    a = ap.parse_args()

    conn = psycopg2.connect(**config.DB_CONFIG)
    if a.rebuild_sample or not SAMPLE_PATH.exists():
        build_sample(conn, a.sample_pct)
    feat_path = HERE / "data" / "features.csv"
    if a.reuse_features and feat_path.exists():
        F = pd.read_csv(feat_path)
    else:
        F = build_features(conn, a.k)
    conn.close()
    d = F.merge(labels(), left_on="tag", right_index=True)
    d.to_csv(feat_path, index=False)
    print(f"  ✓ {len(d)} entries, {len(FEATURE_NAMES)} features; probe median "
          f"{d.probe_ms.median():.2f} ms, {d.probe_pages.max()} pages max")
    print(f"  index loses on {d.index_loses.mean():.0%} of entries")

    X, groups = d[FEATURE_NAMES].values, d["query_id"].values
    oof = pd.DataFrame({"tag": d.tag, "p_lose": 0.0, "fb_pred_log": 0.0, "threshold": 0.0})
    for fold, (tr, te) in enumerate(GroupKFold(5).split(X, groups=groups)):
        dtr = d.iloc[tr]
        thr = choose_threshold(dtr, groups[tr])
        c, r = fit(X[tr], dtr["index_loses"].values, np.log(dtr["fallback_pages"].values))
        oof.loc[oof.index[te], "p_lose"] = c.predict_proba(X[te])[:, 1]
        oof.loc[oof.index[te], "fb_pred_log"] = r.predict(X[te])
        oof.loc[oof.index[te], "threshold"] = thr
        print(f"  fold {fold}: threshold {thr}")
    oof["budget"] = [policy([p], [r], t)[0] for p, r, t in zip(oof.p_lose, oof.fb_pred_log, oof.threshold)]
    oof = oof.merge(d[["tag", "kind", "selectivity", "correlation", "index_loses", "index_pages",
                       "fallback_pages", "planner_pages", "best_pages", "probe_ms", "probe_pages"]], on="tag")
    oof["sim_pages"] = sim_pages(oof["budget"].values, oof)
    (HERE / "results").mkdir(exist_ok=True)
    oof.to_csv(HERE / "results" / "oof_budgets.csv", index=False)

    auc = roc_auc_score(oof.index_loses, oof.p_lose)
    acc = ((oof.p_lose >= oof.threshold) == oof.index_loses.astype(bool)).mean()
    mae = mean_absolute_error(np.log(oof.fallback_pages), oof.fb_pred_log)
    print(f"\n  Out-of-fold: route AUC {auc:.3f}, route accuracy {acc:.1%}, "
          f"fallback-cost error x{np.exp(mae):.2f} (geometric)")

    # final model on everything (for inference via predict_budget)
    thr = choose_threshold(d, groups)
    c, r = fit(X, d["index_loses"].values, np.log(d["fallback_pages"].values))
    with open(HERE / "data" / "gbdt_budget.pkl", "wb") as f:
        pickle.dump({"clf": c, "reg": r, "threshold": thr, "features": FEATURE_NAMES}, f)
    imp = pd.Series(c.booster_.feature_importance("gain"), index=FEATURE_NAMES).sort_values(ascending=False)
    print(f"  ✓ Final model saved (threshold {thr}). Top route features:")
    for n, v in (imp / imp.sum()).head(6).items():
        print(f"      {n:34s} {v:.0%}")


if __name__ == "__main__":
    main()
