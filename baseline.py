"""Reference checks added for context: a logistic-regression baseline on the same
splits, and calibration (Brier score, mean predicted risk) of every final model."""
import json
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import config as C
import evaluation


def main():
    out = {"baseline": {}, "calibration": {}}
    for split, size in C.SPLITS.items():
        Xtr, Xte, ytr, yte = evaluation.get_split(size)
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=1000))
        p = model.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        out["baseline"][split] = {**evaluation.scores(yte, p),
                                  "brier": float(brier_score_loss(yte, p)),
                                  "mean_predicted": float(p.mean()),
                                  "observed": float(yte.mean())}
    for slug in ["randomforest", "xgboost"]:
        d = pd.read_csv(C.RESULTS / f"{slug} predictions.csv")
        for split, g in d.groupby("split"):
            out["calibration"][f"{slug} {split}"] = {
                "brier": float(brier_score_loss(g.y, g.p)),
                "mean_predicted": float(g.p.mean()), "observed": float(g.y.mean())}
    (C.RESULTS / "baseline.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
