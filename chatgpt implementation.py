                     
"""
Student A - ChatGPT independent implementation
Random Forest and XGBoost classification on the supplied MLNN Excel dataset.

Run:
    python Student_A_ChatGPT.py

Optional:
    python Student_A_ChatGPT.py --input "MLNN_assignment_data_2026A(1).xlsx"

Outputs are written to Student_A_ChatGPT_outputs/ beside this script.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
except ImportError:
    print(
        "\nERROR: XGBoost is not installed.\n"
        "Install the required packages with:\n"
        "    pip install xgboost\n"
    )
    raise

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_STATE = 42
sns.set_theme(style="whitegrid", context="notebook")

EXPECTED_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]
FEATURES = EXPECTED_COLUMNS[:-1]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def parse_args():
    parser = argparse.ArgumentParser(description="Student A ML assignment implementation")
    parser.add_argument(
        "--input",
        default="MLNN_assignment_data_2026A(1).xlsx",
        help="Path to the supplied Excel dataset",
    )
    parser.add_argument(
        "--output",
        default="Student_A_ChatGPT_outputs",
        help="Directory for generated results",
    )
    return parser.parse_args()


def locate_input(input_arg: str) -> Path:
    candidate = Path(input_arg).expanduser()
    if candidate.exists():
        return candidate.resolve()

                                        
    beside_script = Path(__file__).resolve().parent / input_arg
    if beside_script.exists():
        return beside_script.resolve()

    raise FileNotFoundError(
        f"Could not find dataset: {input_arg}\n"
        "Place the Excel file in the same folder as this Python script, "
        "or run with --input followed by its full path."
    )


def numeric_value(value):
    """Convert messy numeric strings to floats; unparseable entries become NaN."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()
    if text in {"", "?", "na", "n/a", "nan", "none", "null", "missing", "missing value", "zero"}:
        return np.nan

    text = text.replace('"', "").replace("'", "").replace(",", ".")
                                                                   
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", text)
    if not match:
        return np.nan
    try:
        return float(match.group(0))
    except ValueError:
        return np.nan


def encode_target(value):
    """Map the mixed binary target representations to 0/1."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower().replace('"', "").replace("'", "")
    positive = {"1", "1.0", "yes", "y", "true", "positive", "pos"}
    negative = {"0", "0.0", "no", "n", "false", "negative", "neg"}
    if text in positive:
        return 1
    if text in negative:
        return 0
                                                               
    try:
        number = float(text)
        if number == 1:
            return 1
        if number == 0:
            return 0
    except ValueError:
        pass
    return np.nan


def load_and_clean(path: Path, out_dir: Path):
    """
    The supplied workbook has a blank first row and column names in its
    second row. Read without a header, locate the header row, then clean.
    """
    raw = pd.read_excel(path, header=None, dtype=object)

    header_idx = None
    for idx in range(min(10, len(raw))):
        row_text = [str(v).strip().lower() for v in raw.iloc[idx].tolist()]
        if any("pregnan" in item for item in row_text) and any("outcome" in item or "target" in item for item in row_text):
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError("Could not identify the header row in the Excel workbook.")

    headers = [str(v).strip() if not pd.isna(v) else "" for v in raw.iloc[header_idx].tolist()]
    data = raw.iloc[header_idx + 1:].copy()
    data.columns = headers
    data = data.dropna(how="all").reset_index(drop=True)

                                                                                
    lower_map = {str(c).strip().lower(): c for c in data.columns}

    def find_col(keys):
        for original in data.columns:
            label = str(original).strip().lower()
            if any(key in label for key in keys):
                return original
        return None

    source_columns = {
        "Pregnancies": find_col(["pregnan"]),
        "Glucose": find_col(["glucose"]),
        "BloodPressure": find_col(["blood pressure", "bloodpressure"]),
        "SkinThickness": find_col(["skin"]),
        "Insulin": find_col(["insulin"]),
        "BMI": find_col(["bmi"]),
        "DiabetesPedigreeFunction": find_col(["pedigree"]),
        "Age": find_col(["age"]),
        "Outcome": find_col(["outcome", "target"]),
    }

    missing_columns = [name for name, source in source_columns.items() if source is None]
    if missing_columns:
        raise ValueError(f"Required columns not found: {missing_columns}")

    cleaned = pd.DataFrame()
    for standard_name, source_name in source_columns.items():
        cleaned[standard_name] = data[source_name]

                                                                             
                                                                    
    for col in FEATURES:
        cleaned[col] = cleaned[col].map(numeric_value)

    cleaned["Outcome"] = cleaned["Outcome"].map(encode_target)

    before_rows = len(cleaned)
    missing_target = int(cleaned["Outcome"].isna().sum())
    cleaned = cleaned.dropna(subset=["Outcome"]).copy()
    cleaned["Outcome"] = cleaned["Outcome"].astype(int)

                                                                      
                                                                               
    zero_counts = {}
    for col in ZERO_AS_MISSING:
        zero_counts[col] = int((cleaned[col] == 0).sum())
        cleaned.loc[cleaned[col] == 0, col] = np.nan

                                                                               
                                                                         
    duplicate_count = int(cleaned.duplicated().sum())

                                                                           
                                                                        
    invalid_value_counts = {}
    for col in FEATURES:
        invalid = cleaned[col] < 0
                                                                        
        if col == "Age":
            invalid = invalid | (cleaned[col] > 120)
        invalid_value_counts[col] = int(invalid.sum())
        cleaned.loc[invalid, col] = np.nan

    cleaned = cleaned.reset_index(drop=True)

    audit = {
        "source_file": str(path),
        "raw_workbook_shape": list(raw.shape),
        "header_row_zero_based": int(header_idx),
        "rows_after_header": int(before_rows),
        "rows_removed_for_unrecognised_or_missing_target": missing_target,
        "exact_duplicate_rows_found_and_retained": duplicate_count,
        "invalid_measurements_converted_to_missing": invalid_value_counts,
        "rows_after_cleaning": int(len(cleaned)),
        "feature_columns": FEATURES,
        "target_column": "Outcome",
        "zero_values_treated_as_missing": zero_counts,
        "missing_values_after_cleaning_before_imputation": {
            col: int(cleaned[col].isna().sum()) for col in FEATURES
        },
        "class_counts": {
            str(k): int(v) for k, v in cleaned["Outcome"].value_counts().sort_index().items()
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(out_dir / "cleaned_dataset.csv", index=False)
    with open(out_dir / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return cleaned, audit


def make_eda(cleaned: pd.DataFrame, out_dir: Path):
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

                      
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = cleaned["Outcome"].value_counts().sort_index()
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax)
    ax.set(title="Distribution of Diabetes Outcome", xlabel="Outcome (0 = Negative, 1 = Positive)", ylabel="Number of records")
    for i, value in enumerate(counts.values):
        ax.text(i, value, str(value), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(figures_dir / "01_class_distribution.png", dpi=180)
    plt.close(fig)

                            
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cleaned[FEATURES + ["Outcome"]].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature and Target Correlation Matrix")
    fig.tight_layout()
    fig.savefig(figures_dir / "02_correlation_heatmap.png", dpi=180)
    plt.close(fig)

                              
    long_data = cleaned[FEATURES].melt(var_name="Feature", value_name="Value")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=long_data, x="Feature", y="Value", ax=ax)
    ax.set_title("Distribution and Potential Outliers Across Numerical Features")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Observed value")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(figures_dir / "03_feature_boxplots.png", dpi=180)
    plt.close(fig)

                              
    axes = cleaned[FEATURES].hist(figsize=(13, 10), bins=25, edgecolor="black")
    plt.suptitle("Numerical Feature Distributions", y=1.01)
    plt.tight_layout()
    plt.savefig(figures_dir / "04_feature_histograms.png", dpi=180, bbox_inches="tight")
    plt.close("all")

                                  
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for col, ax in zip(FEATURES, axes.flatten()):
        sns.boxplot(data=cleaned, x="Outcome", y=col, ax=ax)
        ax.set_title(col)
        ax.set_xlabel("Outcome")
    fig.suptitle("Feature Distributions by Outcome Class")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_features_by_outcome.png", dpi=180)
    plt.close(fig)

                     
    cleaned[FEATURES].describe().T.to_csv(out_dir / "descriptive_statistics.csv")


def build_preprocessor():
                                                                                
    return ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), FEATURES)
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def model_spaces(y_train):
    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    scale_pos_weight = negative / positive if positive else 1.0

    rf = RandomForestClassifier(
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf_space = {
        "model__n_estimators": [200, 300, 500, 700],
        "model__max_depth": [None, 4, 6, 8, 12, 16],
        "model__min_samples_split": [2, 5, 10, 15],
        "model__min_samples_leaf": [1, 2, 4, 6],
        "model__max_features": ["sqrt", "log2", 0.8],
    }

    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
    )
    xgb_space = {
        "model__n_estimators": [150, 250, 350, 500],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__reg_lambda": [1, 2, 5, 10],
    }
    return {"Random Forest": (rf, rf_space), "XGBoost": (xgb, xgb_space)}


def evaluate_split(cleaned: pd.DataFrame, split_name: str, test_size: float, out_dir: Path):
    X = cleaned[FEATURES]
    y = cleaned["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    spaces = model_spaces(y_train)
    results = []
    fitted_models = {}

    for model_name, (estimator, search_space) in spaces.items():
        pipeline = Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ])

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=search_space,
            n_iter=12,
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
            verbose=1,
            error_score="raise",
        )
        print(f"\n[{split_name}] Tuning {model_name} ...")
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        probabilities = best_model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        metrics = {
            "split": split_name,
            "test_fraction": test_size,
            "model": model_name,
            "cv_best_roc_auc": float(search.best_score_),
            "test_accuracy": float(accuracy_score(y_test, predictions)),
            "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
            "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
            "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
            "best_parameters": json.dumps(search.best_params_),
        }
        results.append(metrics)
        fitted_models[model_name] = best_model

        split_dir = out_dir / "results" / split_name.replace("/", "_")
        split_dir.mkdir(parents=True, exist_ok=True)

                          
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_test, predictions,
            display_labels=["Negative", "Positive"],
            cmap="Blues",
            ax=ax,
            colorbar=False,
        )
        ax.set_title(f"{model_name} — {split_name} Confusion Matrix")
        fig.tight_layout()
        safe_name = model_name.lower().replace(" ", "_")
        fig.savefig(split_dir / f"{safe_name}_confusion_matrix.png", dpi=180)
        plt.close(fig)

                               
        report = classification_report(
            y_test, predictions,
            target_names=["Negative", "Positive"],
            output_dict=True,
            zero_division=0,
        )
        pd.DataFrame(report).T.to_csv(split_dir / f"{safe_name}_classification_report.csv")

        with open(split_dir / f"{safe_name}_best_parameters.json", "w", encoding="utf-8") as f:
            json.dump(search.best_params_, f, indent=2)

                                                           
        fitted_preprocessor = best_model.named_steps["preprocess"]
        fitted_estimator = best_model.named_steps["model"]
        try:
            feature_names = fitted_preprocessor.get_feature_names_out()
        except Exception:
            feature_names = np.array([f"feature_{i}" for i in range(len(fitted_estimator.feature_importances_))])

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": fitted_estimator.feature_importances_,
        }).sort_values("importance", ascending=False)
        importance_df.to_csv(split_dir / f"{safe_name}_feature_importance.csv", index=False)

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=importance_df.head(12), x="importance", y="feature", ax=ax)
        ax.set_title(f"{model_name} — Feature Importance ({split_name})")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        fig.tight_layout()
        fig.savefig(split_dir / f"{safe_name}_feature_importance.png", dpi=180)
        plt.close(fig)

                                                             
    fig, ax = plt.subplots(figsize=(7, 6))
    for model_name, fitted in fitted_models.items():
        RocCurveDisplay.from_estimator(fitted, X_test, y_test, name=model_name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Chance")
    ax.set_title(f"ROC Curves — {split_name}")
    fig.tight_layout()
    roc_dir = out_dir / "figures"
    fig.savefig(roc_dir / f"06_roc_curves_{split_name.replace('/', '_')}.png", dpi=180)
    plt.close(fig)

    return results


def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    input_path = locate_input(args.input)
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = script_dir / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("STUDENT A — CHATGPT MACHINE-LEARNING IMPLEMENTATION")
    print("=" * 72)
    print(f"Dataset: {input_path}")
    print(f"Output directory: {output_dir}")

    cleaned, audit = load_and_clean(input_path, output_dir)
    print("\nDATA AUDIT")
    print(json.dumps(audit, indent=2))

    make_eda(cleaned, output_dir)

    all_results = []
    all_results.extend(evaluate_split(cleaned, "70_30", 0.30, output_dir))
    all_results.extend(evaluate_split(cleaned, "80_20", 0.20, output_dir))

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output_dir / "model_comparison_results.csv", index=False)

                                                                          
    best_idx = results_df["test_roc_auc"].idxmax()
    best_row = results_df.loc[best_idx]
    summary = {
        "best_observed_test_roc_auc_configuration": {
            "split": str(best_row["split"]),
            "model": str(best_row["model"]),
            "test_roc_auc": float(best_row["test_roc_auc"]),
        },
        "interpretation_caution": (
            "The best test result is descriptive for this particular split. "
            "Do not treat a small difference as proof of general superiority. "
            "Consider cross-validation results, class-specific metrics and "
            "the uncertainty caused by the finite test sample."
        ),
        "metric_guidance": (
            "ROC-AUC evaluates ranking across thresholds. Precision, recall, "
            "F1 and confusion matrices show threshold-specific classification "
            "behaviour. Accuracy should not be interpreted alone when classes "
            "are imbalanced."
        ),
        "tree_model_note": (
            "Random Forest and XGBoost are tree-ensemble methods; epoch-based "
            "learning curves are not the appropriate default visualisation. "
            "ROC curves, confusion matrices and feature importance are used."
        ),
    }
    with open(output_dir / "results_interpretation_notes.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nFINAL MODEL COMPARISON")
    print(results_df[[
        "split", "model", "cv_best_roc_auc", "test_accuracy",
        "test_precision", "test_recall", "test_f1", "test_roc_auc"
    ]].to_string(index=False))

    print("\nCompleted successfully.")
    print(f"All outputs are saved in:\n{output_dir}")
    print("\nPlease send the entire output folder (preferably as a ZIP) back for review.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nEXECUTION FAILED")
        print(f"{type(exc).__name__}: {exc}")
        print(
            "\nPlease send the complete error message and tell me which "
            "Python environment you used."
        )
        sys.exit(1)
