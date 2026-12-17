"""Shared training, tuning and evaluation protocol for both algorithms."""
import json
import platform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
import config as C
from preprocessing import clean


def get_split(test_size):
    """Identical rows for both algorithms, so comparisons are paired."""
    df, _ = clean(save=False)
    X, y = df.drop(columns=C.TARGET), df[C.TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=C.SEED)


def pipeline(model):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


def scores(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "specificity": tn / (tn + fp),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def bootstrap_ci(y, p):
    rng = np.random.default_rng(C.SEED)
    y = np.asarray(y)
    values = []
    while len(values) < C.BOOTSTRAPS:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            values.append(roc_auc_score(y[i], p[i]))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def run(name, estimator, space, weight_param, weight_on, curve_fn):
    """Tune on training folds only, then score the untouched test set once."""
    C.RESULTS.mkdir(exist_ok=True)
    C.FIGS.mkdir(exist_ok=True)
    slug = name.lower().replace(" ", "")
    out = {"model": name, "seed": C.SEED, "folds": C.FOLDS, "iterations": C.ITERATIONS,
           "versions": {"python": platform.python_version(),
                        "scikit-learn": sklearn.__version__}, "splits": {}}
    predictions = []
    for split, size in C.SPLITS.items():
        tag = split.replace("/", "-")
        Xtr, Xte, ytr, yte = get_split(size)
        cv = StratifiedKFold(C.FOLDS, shuffle=True, random_state=C.SEED)
        search = RandomizedSearchCV(pipeline(estimator), space, n_iter=C.ITERATIONS,
                                    scoring="roc_auc", cv=cv, n_jobs=-1,
                                    random_state=C.SEED, return_train_score=True)
        search.fit(Xtr, ytr)
        best, i = search.best_estimator_, search.best_index_
        p = best.predict_proba(Xte)[:, 1]

        # Threshold chosen from out-of-fold TRAINING probabilities (max F1).
        oof = cross_val_predict(best, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        prec, rec, thr = precision_recall_curve(ytr, oof)
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
        threshold = float(thr[np.argmax(f1)])

        # Imbalance ablation: same tuned settings, weighting switched off and on.
        ablation = {}
        for label, value in [("unweighted", 1.0 if name == "XGBoost" else None),
                             ("weighted", weight_on(ytr))]:
            m = clone(best).set_params(**{weight_param: value})
            r = cross_validate(m, Xtr, ytr, cv=cv,
                               scoring=["roc_auc", "recall", "precision"])
            ablation[label] = {k[5:]: float(v.mean()) for k, v in r.items()
                               if k.startswith("test_")}

        perm = permutation_importance(best, Xte, yte, scoring="roc_auc",
                                      n_repeats=30, random_state=C.SEED, n_jobs=-1)
        res = {
            "train_rows": len(ytr), "test_rows": len(yte),
            "test_positives": int(yte.sum()),
            "best_params": {k.replace("model__", "").replace("impute__", "imputer "):
                            v for k, v in search.best_params_.items()},
            "cv_auc_mean": float(search.cv_results_["mean_test_score"][i]),
            "cv_auc_std": float(search.cv_results_["std_test_score"][i]),
            "train_fold_auc": float(search.cv_results_["mean_train_score"][i]),
            "test": scores(yte, p), "test_auc_ci": bootstrap_ci(yte, p),
            "threshold": threshold, "test_tuned_threshold": scores(yte, p, threshold),
            "train_auc": float(roc_auc_score(ytr, best.predict_proba(Xtr)[:, 1])),
            "ablation": ablation,
            "permutation_importance": dict(zip(Xtr.columns, perm.importances_mean.tolist())),
            "permutation_std": dict(zip(Xtr.columns, perm.importances_std.tolist())),
        }
        out["splits"][split] = res
        predictions.append(pd.DataFrame({"split": split, "y": yte.to_numpy(), "p": p}))

        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ConfusionMatrixDisplay.from_predictions(
            yte, (p >= 0.5).astype(int), display_labels=["No", "Yes"], cmap="Blues",
            colorbar=False, ax=ax)
        ax.set_title(f"{name}, {split} (threshold 0.5)", fontsize=9)
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(C.FIGS / f"{slug} confusion {tag}.png", dpi=200)
        plt.close(fig)

        x, train_auc, val_auc, xlabel = curve_fn(best, Xtr, ytr, cv)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(x, train_auc, label="Training folds")
        ax.plot(x, val_auc, label="Validation folds")
        ax.set(title=f"{name}, {split}: ROC-AUC by {xlabel.lower()}",
               xlabel=xlabel, ylabel="Mean ROC-AUC")
        ax.legend()
        fig.tight_layout()
        fig.savefig(C.FIGS / f"{slug} curve {tag}.png", dpi=200)
        plt.close(fig)
        print(f"{name} {split}: CV AUC {res['cv_auc_mean']:.4f}, "
              f"test AUC {res['test']['roc_auc']:.4f}")

    pd.concat(predictions).to_csv(C.RESULTS / f"{slug} predictions.csv", index=False)
    (C.RESULTS / f"{slug}.json").write_text(json.dumps(out, indent=2))
    return out


def compare():
    """Overlay ROC curves and summarise whatever models have been run."""
    found = {}
    for name in ["Random Forest", "XGBoost"]:
        slug = name.lower().replace(" ", "")
        f = C.RESULTS / f"{slug}.json"
        if f.exists():
            found[name] = (json.loads(f.read_text()),
                           pd.read_csv(C.RESULTS / f"{slug} predictions.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, split in zip(axes, C.SPLITS):
        for name, (res, pred) in found.items():
            d = pred[pred.split == split]
            fpr, tpr, _ = roc_curve(d.y, d.p)
            ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(d.y, d.p):.3f})")
        ax.plot([0, 1], [0, 1], "--", c="grey", label="Chance")
        ax.set(title=f"Test ROC, {split}", xlabel="False positive rate",
               ylabel="True positive rate")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGS / "roc curves.png", dpi=200)
    plt.close(fig)

    rows = [{"model": n, "split": s, "cv_auc": v["cv_auc_mean"], **v["test"]}
            for n, (r, _) in found.items() for s, v in r["splits"].items()]
    pd.DataFrame(rows).round(4).to_csv(C.RESULTS / "metrics table.csv", index=False)

    # Paired bootstrap of the AUC difference (XGBoost minus Random Forest).
    paired = {}
    if len(found) == 2:
        for split in C.SPLITS:
            a, b = [found[n][1][found[n][1]["split"] == split]
                    for n in ["XGBoost", "Random Forest"]]
            y, pa, pb = a.y.to_numpy(), a.p.to_numpy(), b.p.to_numpy()
            assert (y == b.y.to_numpy()).all()
            rng, diffs = np.random.default_rng(C.SEED), []
            while len(diffs) < C.BOOTSTRAPS:
                i = rng.integers(0, len(y), len(y))
                if y[i].min() != y[i].max():
                    diffs.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
            paired[split] = {
                "difference": float(roc_auc_score(y, pa) - roc_auc_score(y, pb)),
                "ci": [float(v) for v in np.percentile(diffs, [2.5, 97.5])]}
    (C.RESULTS / "paired.json").write_text(json.dumps(paired, indent=2))
