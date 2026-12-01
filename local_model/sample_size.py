"""How small can the in-memory sample be? Lean model, 5-fold grouped CV, simulated pages. LOCAL ONLY."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, psycopg2
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config
from utils.workload import load_workload, parse_pg_vector
from local_model.probe import LEAN_FEATURES, Probe
import local_model.robustness as R

conn = psycopg2.connect(**config.DB_CONFIG)
entries = load_workload(conn)
base = R.D.set_index("tag")
rows = []
for pct in [0.5, 1, 2, 5, 10]:
    with conn.cursor() as cur:
        cur.execute(f"SELECT {config.ID_COLUMN}, fvs_tags, {config.VECTOR_COLUMN}::text FROM {config.TABLE_NAME} "
                    "TABLESAMPLE BERNOULLI (%s) REPEATABLE (1)", (pct,))
        rs = cur.fetchall()
    conn.rollback()
    emb = np.stack([parse_pg_vector(r[2]) for r in rs]).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    tags = np.empty(len(rs), dtype=object); tags[:] = [np.array(r[1]) for r in rs]
    inv = {}
    for i, ts in enumerate(tags):
        for t in ts: inv.setdefault(int(t), np.zeros(len(rs), bool))[i] = True
    pr = Probe({"ids": np.array([r[0] for r in rs]), "emb": emb, "tags": tags, "inv": inv, "n_total": 50000}, lean=True)
    F = pd.DataFrame([dict(zip(LEAN_FEATURES, pr.features(e["vec"], {"filter_tags": e["filter_tags"], "k": 10, "conn": conn})),
                           tag=e["tag"]) for e in entries]).set_index("tag")
    D = base.drop(columns=LEAN_FEATURES).join(F).reset_index()
    p = np.zeros(len(D))
    for tr, te in GroupKFold(5).split(D, groups=D.query_id):
        p[te] = R.train_predict(D.iloc[tr], D.iloc[te], LEAN_FEATURES)
    s = R.score(D, p)
    rows.append({"sample_%": pct, "rows": len(rs), "memory_MB": round(emb.nbytes / 1e6, 1),
                 "regret_removed_%": round(s["removed_%"], 1), "pages_vs_planner_%": round(s["pages_vs_planner_%"], 1)})
    print(rows[-1], flush=True)
conn.close()
pd.DataFrame(rows).to_csv(HERE / "results" / "sample_size.csv", index=False)

# held-out regimes, lean features
D = R.D
tests = {"two-tag (trained single-tag only)": D.kind == "conjunction",
         "negative corr unseen": D.correlation == "negative",
         "positive corr unseen": D.correlation == "positive",
         "1% unseen (trained 10%+50%)": D.selectivity == 0.01}
for n, m in tests.items():
    s = R.score(D[m], R.train_predict(D[~m], D[m], LEAN_FEATURES))
    print(f"  held out {n:36s} removed {s['removed_%']:6.1f}%  pages vs planner {s['pages_vs_planner_%']:6.1f}%  "
          f"(perfect budget {s['perfect_budget_vs_planner_%']:.1f}%)")
