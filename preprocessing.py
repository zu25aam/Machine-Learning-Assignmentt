"""Deterministic cleaning of the raw workbook.

Only row-wise rules are applied here (parsing, range checks, de-duplication).
Nothing is learned from the data, so doing this before the split cannot leak.
Imputation is learned later, inside the model pipeline, on training rows only.
"""
import json
import numpy as np
import pandas as pd
import config as C

NAMES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
         "Insulin", "BMI", "DPF", "Age", C.TARGET]
MISSING = {"", "?", "n/a", "na", "null", "none", "missing", "nan"}
POSITIVE = {"1", "yes", "true", "pos", "positive"}
NEGATIVE = {"0", "no", "false", "neg", "negative"}
UNITS = r"\s*(mg/dl|mmhg|kg/m2|mu\s*u/ml)$"
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_raw():
    """Sheet 'Data': first row is blank, the header is on the second row."""
    df = pd.read_excel(C.RAW, sheet_name="Data", header=1, dtype=object,
                       keep_default_na=False)
    df.columns = NAMES
    return df


def token(value):
    """Lower-case text with stray quotes and spaces removed."""
    return str(value).strip().strip("\"'").strip().lower()


def to_number(series):
    text = series.map(token)
    text = text.mask(text.isin(MISSING))
    text = (text.str.replace(UNITS, "", regex=True)
                .str.replace(",", ".", regex=False)
                .replace("zero", "0"))
    out = pd.to_numeric(text, errors="coerce")
    bad = text[out.isna() & text.notna()]
    if len(bad):
        raise ValueError(f"Unparsed values in {series.name}: {bad.unique()}")
    return out.astype(float)


def to_target(series):
    text = series.map(token)
    unknown = set(text) - POSITIVE - NEGATIVE
    if unknown:
        raise ValueError(f"Unknown target labels: {unknown}")
    return text.isin(POSITIVE).astype(int)


def clean(save=True):
    raw = load_raw()
    log = {"raw_rows": len(raw), "features": len(NAMES) - 1,
           "raw_labels": {repr(k): int(v) for k, v in raw[C.TARGET].map(repr).map(
               lambda s: s).value_counts().items()}}
    log["non_numeric_cells"] = {
        c: int(raw[c].map(lambda v: isinstance(v, str)).sum()) for c in NAMES}

    df = pd.DataFrame({c: to_number(raw[c]) for c in NAMES[:-1]})
    df[C.TARGET] = to_target(raw[C.TARGET])
    log["text_missing"] = {c: int(df[c].isna().sum()) for c in NAMES[:-1]}

    invalid = {"BloodPressure": df.BloodPressure < 0,           # -999 sentinel
               "Age": (df.Age < 18) | (df.Age > 120)}            # -25 and 500
    log["out_of_range"] = {}
    for col, mask in invalid.items():
        log["out_of_range"][col] = int(mask.sum())
        df.loc[mask, col] = np.nan

    log["zeros_to_missing"] = {}
    for col in ZERO_IS_MISSING:
        log["zeros_to_missing"][col] = int((df[col] == 0).sum())
        df[col] = df[col].mask(df[col] == 0)
    log["valid_zero_pregnancies"] = int((df.Pregnancies == 0).sum())

    log["duplicates_removed"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log["clean_rows"] = len(df)
    log["class_counts"] = {int(k): int(v) for k, v in df[C.TARGET].value_counts().items()}
    log["missing_after"] = {c: int(df[c].isna().sum()) for c in NAMES[:-1]}
    log["complete_rows"] = int(df.dropna().shape[0])
    log["missing_rate_by_class"] = {
        c: {int(k): round(float(v), 3) for k, v in
            df[c].isna().groupby(df[C.TARGET]).mean().items()} for c in NAMES[:-1]}

    # Check that 1 really means "diabetic": glucose should be higher for every
    # spelling mapped to 1 than for every spelling mapped to 0.
    check = pd.DataFrame({"label": raw[C.TARGET].map(token),
                          "glucose": to_number(raw.Glucose).replace(0, np.nan)})
    log["glucose_by_label"] = {k: round(float(v), 1) for k, v in
                               check.groupby("label").glucose.mean().items()}
    if save:
        C.RESULTS.mkdir(exist_ok=True)
        df.to_csv(C.CLEAN, index=False)
        (C.RESULTS / "cleaning.json").write_text(json.dumps(log, indent=2))
    return df, log


if __name__ == "__main__":
    print(json.dumps(clean()[1], indent=2))
