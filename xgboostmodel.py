"""XGBoost: tuning, evaluation and figures."""
import numpy as np
from sklearn.base import clone
import xgboost
from xgboost import XGBClassifier
import config as C
import evaluation


def ratio(y):
    """Negative-to-positive ratio, computed from training labels only."""
    return float((y == 0).sum() / (y == 1).sum())


def space(y):
    return {
        "impute__add_indicator": [True, False],
        "model__n_estimators": [50, 100, 200, 300, 500],
        "model__learning_rate": [0.01, 0.02, 0.05, 0.1],
        "model__max_depth": [2, 3, 4, 5],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__subsample": [0.6, 0.8, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__reg_lambda": [1, 3, 10],
        "model__reg_alpha": [0, 0.1, 1],
        "model__gamma": [0, 0.5, 1],
        "model__scale_pos_weight": [1.0, ratio(y)],
    }


def curve(best, X, y, cv):
    """Cross-validated AUC after each boosting round (the XGBoost 'epoch')."""
    train, val = [], []
    for tr, va in cv.split(X, y):
        imputer = clone(best.named_steps["impute"]).fit(X.iloc[tr])
        a, b = imputer.transform(X.iloc[tr]), imputer.transform(X.iloc[va])
        model = clone(best.named_steps["model"])
        model.fit(a, y.iloc[tr], eval_set=[(a, y.iloc[tr]), (b, y.iloc[va])],
                  verbose=False)
        history = model.evals_result()
        train.append(history["validation_0"]["auc"])
        val.append(history["validation_1"]["auc"])
    train, val = np.mean(train, axis=0), np.mean(val, axis=0)
    return np.arange(1, len(val) + 1), train, val, "Boosting round"


def main():
    # Both splits are stratified, so one ratio from the 80% training set applies.
    _, _, ytr, _ = evaluation.get_split(0.20)
    model = XGBClassifier(objective="binary:logistic", eval_metric="auc",
                          tree_method="hist", random_state=C.SEED, n_jobs=1)
    out = evaluation.run("XGBoost", model, space(ytr), "model__scale_pos_weight",
                         ratio, curve)
    out["versions"]["xgboost"] = xgboost.__version__
    import json
    (C.RESULTS / "xgboost.json").write_text(json.dumps(out, indent=2))
    evaluation.compare()


if __name__ == "__main__":
    main()
