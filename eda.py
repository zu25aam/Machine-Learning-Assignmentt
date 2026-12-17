"""Exploratory figures. Descriptive only: no modelling choice is fitted here."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import config as C
from preprocessing import clean

LABELS = {"Pregnancies": "Pregnancies (count)", "Glucose": "Glucose (mg/dL)",
          "BloodPressure": "Blood pressure (mmHg)", "SkinThickness": "Skin thickness (mm)",
          "Insulin": "Insulin (mu U/ml)", "BMI": "BMI (kg/m2)",
          "DPF": "Pedigree function (score)", "Age": "Age (years)"}


def save(fig, name):
    C.FIGS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGS / name, dpi=200)
    plt.close(fig)


def main():
    df, _ = clean()
    sns.set_theme(style="whitegrid", font_scale=0.9)
    y = df[C.TARGET].map({0: "No diabetes", 1: "Diabetes"})
    order = ["No diabetes", "Diabetes"]

    fig, ax = plt.subplots(figsize=(5, 3.2))
    counts = y.value_counts()[order]
    bars = ax.bar(order, counts, color=["#4C72B0", "#DD8452"])
    ax.bar_label(bars, [f"{v} ({v / len(df):.1%})" for v in counts])
    ax.set(title="Target class distribution", xlabel="Outcome", ylabel="Patients",
           ylim=(0, counts.max() * 1.15))
    save(fig, "class distribution.png")

    fig, ax = plt.subplots(figsize=(7, 5.6))
    corr = df.corr(method="spearman")
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, bool), 1), annot=True, fmt=".2f",
                cmap="vlag", vmin=-1, vmax=1, ax=ax, cbar_kws={"label": "Spearman rho"})
    ax.set(title="Spearman correlation (pairwise complete values)",
           xlabel="Variable", ylabel="Variable")
    save(fig, "correlation heatmap.png")

    for name, title in [("distributions.png", "hist"), ("boxplots.png", "box"),
                        ("target relationships.png", "rate")]:
        fig, axes = plt.subplots(2, 4, figsize=(11, 5.2))
        for ax, col in zip(axes.flat, LABELS):
            if title == "hist":
                sns.histplot(x=df[col], hue=y, hue_order=order, ax=ax, stat="density",
                             common_norm=False, element="step", legend=col == "Pregnancies")
                ax.set(xlabel=LABELS[col], ylabel="Density", title=col)
            elif title == "box":
                sns.boxplot(x=y, y=df[col], order=order, ax=ax, hue=y, hue_order=order,
                            legend=False, fliersize=2)
                ax.set(xlabel="", ylabel=LABELS[col], title=col)
            else:
                # Diabetes rate per quantile bin of the observed values.
                ok = df[col].notna()
                bins = df.loc[ok, col].rank(method="first")
                q = (bins - 1) * 5 // ok.sum()
                g = df[ok].groupby(q)
                ax.plot(g[col].median(), g[C.TARGET].mean(), marker="o")
                ax.axhline(df[C.TARGET].mean(), ls="--", c="grey", lw=1)
                ax.set(xlabel=LABELS[col], ylabel="Diabetes rate", title=col, ylim=(0, 0.85))
        head = {"hist": "Feature distributions by outcome",
                "box": "Boxplots by outcome (potential outliers)",
                "rate": "Diabetes rate across feature quintiles (dashed: overall rate)"}[title]
        fig.suptitle(head)
        save(fig, name)

    iqr = df[list(LABELS)].quantile(0.75) - df[list(LABELS)].quantile(0.25)
    low = df[list(LABELS)].quantile(0.25) - 1.5 * iqr
    high = df[list(LABELS)].quantile(0.75) + 1.5 * iqr
    stats = df.describe().T
    stats["iqr_outliers"] = ((df[list(LABELS)] < low) | (df[list(LABELS)] > high)).sum()
    stats["corr_with_outcome"] = df.corr(method="spearman")[C.TARGET]
    stats.round(3).to_csv(C.RESULTS / "eda summary.csv")
    print(stats.round(2).to_string())


if __name__ == "__main__":
    main()
