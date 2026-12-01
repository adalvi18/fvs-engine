"""Out-of-fold budgets for the LEAN model (sample features only, no EXPLAIN). LOCAL ONLY.
   python local_model/train_lean.py   -> results/oof_budgets_lean.csv, data/gbdt_budget_lean.pkl"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, psycopg2
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config
from utils.workload import load_workload
from local_model.probe import LEAN_FEATURES, Probe, load_sample
import local_model.train as T

D = pd.read_csv(HERE / "data" / "features.csv")
# live lean-probe cost per entry
conn = psycopg2.connect(**config.DB_CONFIG)
probe, ms = Probe(load_sample(), lean=True), {}
for e in load_workload(conn):
    probe.features(e["vec"], {"filter_tags": e["filter_tags"], "k": config.DEFAULT_K, "conn": conn})
    ms[e["tag"]] = probe.last_ms
conn.close()

T.FEATURE_NAMES = LEAN_FEATURES
X, g = D[LEAN_FEATURES].values, D["query_id"].values
out = []
for tr, te in GroupKFold(5).split(X, groups=g):
    dtr, dte = D.iloc[tr], D.iloc[te]
    thr = T.choose_threshold(dtr, g[tr])
    c, r = T.fit(X[tr], dtr["index_loses"].values, np.log(dtr["fallback_pages"].values))
    pl, rl = c.predict_proba(X[te])[:, 1], r.predict(X[te])
    b = T.policy(pl, rl, thr)
    out.append(pd.DataFrame({"tag": dte.tag.values, "budget": b, "threshold": thr,
                             "p_lose": pl, "fb_pred_log": rl}))
o = pd.concat(out).merge(D[["tag", "kind", "selectivity", "correlation", "index_loses", "index_pages",
                            "fallback_pages", "planner_pages", "best_pages"]], on="tag")
o["probe_ms"], o["probe_pages"] = o.tag.map(ms), 0
o["sim_pages"] = T.sim_pages(o.budget.values, o)
o.to_csv(HERE / "results" / "oof_budgets_lean.csv", index=False)
thr = T.choose_threshold(D, g)
c, r = T.fit(X, D["index_loses"].values, np.log(D["fallback_pages"].values))
pickle.dump({"clf": c, "reg": r, "threshold": thr, "features": LEAN_FEATURES},
            open(HERE / "data" / "gbdt_budget_lean.pkl", "wb"))
print(f"  ✓ lean OOF budgets; probe median {o.probe_ms.median():.3f} ms, p95 {o.probe_ms.quantile(.95):.3f} ms")
