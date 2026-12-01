"""Train the two heads, in two flavours each.

    cost head    predicts pages needed          (becomes the page budget)
    recall head  predicts rows needed           (becomes the fetch cap)
    l2           standard regression loss
    quantile     quantile loss at tau, a conservative (lower-bound style) prediction (ANNiE)

Targets are modelled in log space (E2E): y = log1p(label). Models are trained on the
train split only; validation metrics are printed. Do NOT touch the test split here.

Run:  python -m estimator.train    -> data/artifacts/models.joblib
"""
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import artifacts_dir, load_config
from estimator.features import FEATURE_COLUMNS

TARGETS = {"pages": "label_pages", "rows": "label_rows"}


def load_table(art):
    feats = pd.read_parquet(art / "features.parquet")
    labels = pd.read_parquet(art / "labels.parquet")
    queries = pd.read_parquet(art / "queries.parquet")
    return feats.merge(labels, on="qid").merge(queries, on="qid")


def make_model(cfg, flavour):
    params = dict(cfg["estimator"]["lgbm"], verbose=-1)
    if flavour == "quantile":
        params.update(objective="quantile", alpha=cfg["estimator"]["quantile_tau"])
    return lgb.LGBMRegressor(**params)


def predict_costs(models, feats):
    """Return a frame with pred_<target>_<flavour> columns (values in pages / rows)."""
    out = pd.DataFrame({"qid": feats["qid"].values})
    for name, model in models.items():
        out[f"pred_{name}"] = np.expm1(model.predict(feats[FEATURE_COLUMNS]))
    return out


def main():
    cfg = load_config()
    art = artifacts_dir(cfg)
    data = load_table(art)
    train, val = data[data["split"] == "train"], data[data["split"] == "val"]
    print(f"train {len(train)} queries, val {len(val)} queries")

    models = {}
    for target, col in TARGETS.items():
        for flavour in ("l2", "quantile"):
            m = make_model(cfg, flavour)
            m.fit(train[FEATURE_COLUMNS], np.log1p(train[col]))
            models[f"{target}_{flavour}"] = m

            pred = m.predict(val[FEATURE_COLUMNS])
            true = np.log1p(val[col])
            mae = float(np.mean(np.abs(pred - true)))
            rho = spearmanr(pred, true).correlation
            cover = float(np.mean(pred >= true))
            print(f"{target:6s} {flavour:8s} val MAE(log) {mae:5.2f}  spearman {rho:5.2f}  "
                  f"share of queries with pred >= true: {cover:4.0%}")

    joblib.dump(models, art / "models.joblib")
    print("saved models.joblib")


if __name__ == "__main__":
    main()
