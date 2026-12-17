"""Random Forest: tuning, evaluation and figures."""
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import config as C
import evaluation

SPACE = {
    "impute__add_indicator": [True, False],
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [3, 4, 5, 6, 8, None],
    "model__min_samples_leaf": [1, 3, 5, 10, 20],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__max_features": ["sqrt", "log2", 0.5],
    "model__class_weight": [None, "balanced", "balanced_subsample"],
}


def curve(best, X, y, cv):
    """A forest has no epochs; the comparable axis is the number of trees."""
    sizes = [10, 25, 50, 100, 150, 200, 300, 400, 500]
    train, val = np.zeros(len(sizes)), np.zeros(len(sizes))
    for tr, va in cv.split(X, y):
        for k, n in enumerate(sizes):
            m = clone(best).set_params(model__n_estimators=n)
            m.fit(X.iloc[tr], y.iloc[tr])
            train[k] += roc_auc_score(y.iloc[tr], m.predict_proba(X.iloc[tr])[:, 1])
            val[k] += roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1])
    return sizes, train / C.FOLDS, val / C.FOLDS, "Number of trees"


def main():
    evaluation.run("Random Forest",
                   RandomForestClassifier(random_state=C.SEED, n_jobs=1),
                   SPACE, "model__class_weight", lambda y: "balanced", curve)
    evaluation.compare()


if __name__ == "__main__":
    main()
