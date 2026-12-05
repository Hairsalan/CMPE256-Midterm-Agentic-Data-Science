"""Phase 2 exploratory data analysis on the TRAINING split only.

Writes five figures to reports/figures/ and the findings to reports/phase2_eda.md.
Every number in the report is computed here from data/splits/train.csv.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # file output only, no display needed
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from adult_income.data import (  # noqa: E402
    NEGATIVE_LABEL, POSITIVE_LABEL, PROJECT_ROOT, TARGET, read_split,
)
from adult_income.features import (  # noqa: E402
    CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, NUMERIC_FEATURES, RARE_CATEGORY_MIN_FREQUENCY,
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
EDA_REPORT = REPORT_DIR / "phase2_eda.md"

# Validated two-class palette (dataviz reference palette, light mode): blue = <=50K, orange = >50K.
CLASS_COLORS = {NEGATIVE_LABEL: "#257de0", POSITIVE_LABEL: "#f47230"}
SINGLE_SERIES = "#257de0"
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#efefef", "#ec4647"])

FAIRNESS_ONLY = ["sex", "race"]


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "text.color": TEXT_PRIMARY, "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    })


def positive_rate(s: pd.Series) -> float:
    return float((s == POSITIVE_LABEL).mean())


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- figures

def fig_target(df: pd.DataFrame, path) -> None:
    counts = df[TARGET].value_counts().reindex([NEGATIVE_LABEL, POSITIVE_LABEL])
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    bars = ax.barh(counts.index, counts.values, height=0.55,
                   color=[CLASS_COLORS[c] for c in counts.index], edgecolor="white", linewidth=2)
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_width() + len(df) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{n:,}  ({pct(n / len(df))})", va="center", color=TEXT_PRIMARY)
    ax.set_xlim(0, counts.max() * 1.3)
    ax.set_xlabel("Rows in training split")
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Target distribution (training split, n = {len(df):,})", loc="left")
    fig.savefig(path)
    plt.close(fig)


def fig_missing(df: pd.DataFrame, missing_cols: list[str], path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1.3]})
    shares = df[missing_cols].isna().mean().sort_values()
    left.barh(shares.index, shares.values * 100, height=0.55, color=SINGLE_SERIES)
    for i, v in enumerate(shares.values):
        left.text(v * 100 + 0.1, i, pct(v), va="center", color=TEXT_PRIMARY)
    left.set_xlabel("% of rows missing")
    left.set_xlim(0, shares.max() * 100 * 1.35)
    left.grid(axis="y", visible=False)
    left.set_title("Missing values by column", loc="left")

    labels, rates = [], []
    for col in missing_cols:
        for state, mask in (("present", df[col].notna()), ("missing", df[col].isna())):
            labels.append(f"{col}: {state}")
            rates.append(positive_rate(df.loc[mask, TARGET]))
    y = np.arange(len(labels))[::-1]
    right.barh(y, np.array(rates) * 100, height=0.6, color=SINGLE_SERIES)
    right.set_yticks(y, labels)
    for yi, r in zip(y, rates):
        right.text(r * 100 + 0.4, yi, pct(r), va="center", color=TEXT_PRIMARY)
    overall = positive_rate(df[TARGET]) * 100
    right.axvline(overall, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    right.text(overall, -0.75, f" overall {overall:.1f}%", color=TEXT_SECONDARY, va="center", fontsize=8)
    right.set_ylim(-1.0, len(labels) - 0.5)
    right.set_xlabel("% earning >50K")
    right.set_xlim(0, max(rates) * 100 * 1.3)
    right.grid(axis="y", visible=False)
    right.set_title("Share earning >50K, by missingness", loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_numeric(df: pd.DataFrame, path) -> None:
    cols = NUMERIC_FEATURES + ["fnlwgt"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, col in zip(axes.flat, cols):
        values = df[col].astype(float)
        log_scale = col in ("capital-gain", "capital-loss", "fnlwgt")
        if log_scale:
            values = np.log1p(values)
        bins = np.histogram_bin_edges(values, bins=30)
        for label in (NEGATIVE_LABEL, POSITIVE_LABEL):
            ax.hist(values[df[TARGET] == label], bins=bins, density=True, histtype="step",
                    linewidth=2, color=CLASS_COLORS[label], label=label)
        title = col + ("  (excluded, D2)" if col == "fnlwgt" else "")
        ax.set_title(title, loc="left")
        ax.set_xlabel("log(1 + value)" if log_scale else "value")
        ax.set_yticks([])
    axes.flat[0].legend(frameon=False, title="income")
    fig.suptitle("Numeric feature distributions by income class (density, training split)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_categorical(df: pd.DataFrame, path) -> None:
    cols = CATEGORICAL_FEATURES + FAIRNESS_ONLY
    fig, axes = plt.subplots(4, 2, figsize=(11, 15))
    overall = positive_rate(df[TARGET]) * 100
    for ax, col in zip(axes.flat, cols):
        values = df[col].fillna("Missing")
        counts = values.value_counts()
        keep = counts.index[:10] if col == "native-country" else counts.index
        rates = df.groupby(values)[TARGET].apply(positive_rate).loc[keep].sort_values()
        ax.barh(rates.index, rates.values * 100, height=0.6, color=SINGLE_SERIES, zorder=2)
        for i, (cat, r) in enumerate(rates.items()):
            ax.text(r * 100 + 0.8, i, f"{pct(r)}  (n={counts[cat]:,})", va="center", fontsize=8,
                    color=TEXT_PRIMARY, zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        ax.axvline(overall, color=TEXT_SECONDARY, linestyle="--", linewidth=1, zorder=3)
        ax.set_ylim(-0.6, max(len(rates), 8) - 0.4)  # same bar thickness in every panel
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
        suffix = "  (top 10 by count)" if col == "native-country" else ""
        suffix += "  (fairness only, not a feature)" if col in FAIRNESS_ONLY else ""
        ax.set_title(col + suffix, loc="left")
        ax.set_xlabel("% earning >50K")
    axes.flat[-1].axis("off")
    fig.suptitle(f"Share earning >50K by category (dashed line = overall {overall:.1f}%)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path)
    plt.close(fig)


def fig_correlation(corr: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8, color=TEXT_PRIMARY)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman correlation")
    ax.set_title("Spearman correlation: numeric columns and target (training split)", loc="left")
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- report

def md_table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def main() -> None:
    style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = read_split("train")  # training split ONLY; the holdout is never read in this phase
    n = len(df)
    is_pos = df[TARGET] == POSITIVE_LABEL
    overall = positive_rate(df[TARGET])

    missing_cols = [c for c in df.columns if df[c].isna().any()]
    numeric_all = NUMERIC_FEATURES + ["fnlwgt"]
    corr = df[numeric_all].assign(**{"income >50K": is_pos.astype(int)}).corr(method="spearman")

    figures = {
        "fig1_target_distribution.png": lambda p: fig_target(df, p),
        "fig2_missing_values.png": lambda p: fig_missing(df, missing_cols, p),
        "fig3_numeric_distributions.png": lambda p: fig_numeric(df, p),
        "fig4_categorical_positive_rates.png": lambda p: fig_categorical(df, p),
        "fig5_correlation_heatmap.png": lambda p: fig_correlation(corr, p),
    }
    for name, draw in figures.items():
        draw(FIGURE_DIR / name)

    # --- statistics used in the report
    counts = df[TARGET].value_counts()
    edu_map_unique = (df.groupby("education")["education-num"].nunique().max() == 1
                      and df.groupby("education-num")["education"].nunique().max() == 1)
    miss_rate = {c: (positive_rate(df.loc[df[c].isna(), TARGET]), positive_rate(df.loc[df[c].notna(), TARGET]))
                 for c in missing_cols}
    both_missing = int((df["workclass"].isna() & df["occupation"].isna()).sum())
    occ_only = df.loc[df["occupation"].isna() & df["workclass"].notna(), "workclass"].value_counts()
    zero_gain, zero_loss = (df["capital-gain"] == 0).mean(), (df["capital-loss"] == 0).mean()
    topcoded = int((df["capital-gain"] == 99999).sum())
    target_corr = corr["income >50K"].drop("income >50K").sort_values(key=abs, ascending=False)
    feat_corr = corr.loc[NUMERIC_FEATURES, NUMERIC_FEATURES].where(
        ~np.eye(len(NUMERIC_FEATURES), dtype=bool)).abs().stack()
    max_pair, max_pair_val = feat_corr.idxmax(), feat_corr.max()

    lines = [
        "# Phase 2: Exploratory Data Analysis — Training Split Only",
        "",
        f"Source: `data/splits/train.csv` ({n:,} rows). The holdout split was **not** read.",
        "Generated by `python scripts/run_phase2.py`; every number is computed from the data.",
        "",
        "## 1. Target distribution",
        "",
        *md_table(["Class", "Rows", "Share"], [
            [NEGATIVE_LABEL, f"{counts[NEGATIVE_LABEL]:,}", pct(counts[NEGATIVE_LABEL] / n)],
            [POSITIVE_LABEL, f"{counts[POSITIVE_LABEL]:,}", pct(counts[POSITIVE_LABEL] / n)],
        ]),
        "",
        f"The classes are imbalanced (about {counts[NEGATIVE_LABEL] / counts[POSITIVE_LABEL]:.1f} negatives per positive). "
        f"A model that always predicts `{NEGATIVE_LABEL}` is {pct(1 - overall)} accurate, so accuracy alone "
        "is a weak signal; ROC-AUC and average precision are more informative.",
        "",
        "![Target distribution](figures/fig1_target_distribution.png)",
        "",
        "## 2. Missing values",
        "",
        *md_table(["Column", "Missing rows", "Missing %", "% >50K when missing", "% >50K when present"], [
            [f"`{c}`", f"{df[c].isna().sum():,}", pct(df[c].isna().mean()), pct(miss_rate[c][0]), pct(miss_rate[c][1])]
            for c in missing_cols
        ]),
        "",
        f"- `workclass` and `occupation` are missing together in {both_missing:,} rows; `occupation` is "
        f"missing alone in {int(occ_only.sum())} rows, all with workclass "
        + ", ".join(f"`{k}` ({v})" for k, v in occ_only.items()) + ".",
        f"- Missingness is informative: rows with missing `workclass` earn >50K at {pct(miss_rate['workclass'][0])} "
        f"versus {pct(miss_rate['workclass'][1])} otherwise. Imputing the most frequent category would hide this, "
        "so missing categorical values become an explicit `Missing` category (imputation inside the Pipeline).",
        "",
        "![Missing values](figures/fig2_missing_values.png)",
        "",
        "## 3. Numeric features",
        "",
        *md_table(["Feature", "Mean (<=50K)", "Mean (>50K)", "Median", "Min", "Max", "% zero"], [
            [f"`{c}`" + (" (excluded)" if c == "fnlwgt" else ""),
             f"{df.loc[~is_pos, c].mean():,.1f}", f"{df.loc[is_pos, c].mean():,.1f}",
             f"{df[c].median():,.0f}", f"{df[c].min():,}", f"{df[c].max():,}", pct((df[c] == 0).mean())]
            for c in numeric_all
        ]),
        "",
        f"- `capital-gain` is zero for {pct(zero_gain)} of rows and `capital-loss` for {pct(zero_loss)}; both are "
        f"heavily right-skewed. `capital-gain` is top-coded at 99,999 ({topcoded} rows).",
        f"- `age`, `education-num` and `hours-per-week` are clearly higher on average for the >50K class.",
        f"- `fnlwgt` has almost the same mean in both classes and a Spearman correlation with the target of "
        f"{corr.loc['fnlwgt', 'income >50K']:.3f}; it is excluded from model features (D2).",
        "",
        "![Numeric distributions](figures/fig3_numeric_distributions.png)",
        "",
        "## 4. Categorical features",
        "",
    ]
    cat_rows = []
    for c in CATEGORICAL_FEATURES + FAIRNESS_ONLY:
        values = df[c].fillna("Missing")
        rates = df.groupby(values)[TARGET].apply(positive_rate)
        vc = values.value_counts()
        cat_rows.append([
            f"`{c}`" + (" (fairness only)" if c in FAIRNESS_ONLY else ""), len(vc),
            f"{vc.index[0]} ({pct(vc.iloc[0] / n)})",
            f"{rates.idxmax()} ({pct(rates.max())}, n={vc[rates.idxmax()]:,})",
            f"{rates.idxmin()} ({pct(rates.min())}, n={vc[rates.idxmin()]:,})",
            int((vc < RARE_CATEGORY_MIN_FREQUENCY).sum()),
        ])
    lines += ["Category counts include `Missing` where values are missing. Rates for small categories "
              "(see n) are unreliable.", ""]
    lines += md_table(["Column", "Categories", "Most common", "Highest % >50K", "Lowest % >50K",
                       f"Categories < {RARE_CATEGORY_MIN_FREQUENCY} rows"], cat_rows)
    rel = df.groupby("relationship")[TARGET].apply(positive_rate)
    sex_rates = df.groupby("sex")[TARGET].apply(positive_rate)
    lines += [
        "",
        f"- `relationship` and `marital-status` separate the classes strongly (e.g. `Husband` {pct(rel['Husband'])}, "
        f"`Wife` {pct(rel['Wife'])}, `Own-child` {pct(rel['Own-child'])} earning >50K).",
        f"- `native-country` is dominated by `United-States` ({pct((df['native-country'] == 'United-States').mean())}); "
        f"rare countries are grouped into an infrequent category by the encoder (min frequency "
        f"{RARE_CATEGORY_MIN_FREQUENCY}, learned on training folds only).",
        f"- `education` maps one-to-one onto `education-num` in the training data: **{edu_map_unique}**. "
        "Only `education-num` is used as a feature.",
        f"- Fairness context: {pct(sex_rates['Male'])} of men vs {pct(sex_rates['Female'])} of women earn >50K. "
        "`sex` and `race` are excluded from model features (D3), but `relationship` (`Husband`/`Wife`) "
        "is a strong proxy for sex, so excluding `sex` does not remove sex information from the model. "
        "This must be examined in the fairness analysis.",
        "",
        "![Categorical positive rates](figures/fig4_categorical_positive_rates.png)",
        "",
        "## 5. Correlation analysis",
        "",
        "Spearman (rank) correlation is used because `capital-gain` and `capital-loss` are highly skewed.",
        "",
        *md_table(["Column", "Spearman correlation with income >50K"],
                  [[f"`{c}`", f"{v:.3f}"] for c, v in target_corr.items()]),
        "",
        f"- The strongest pairwise correlation among numeric model features is `{max_pair[0]}`–`{max_pair[1]}` "
        f"(|ρ| = {max_pair_val:.3f}), so multicollinearity among numeric features is not a concern.",
        "",
        "![Correlation heatmap](figures/fig5_correlation_heatmap.png)",
        "",
        "## 6. Implications for preprocessing (all fit inside the Pipeline on training folds)",
        "",
        "- Numeric features: median imputation (no numeric values are missing, but the step guards new data) "
        "and standard scaling.",
        "- Categorical features: constant `Missing` imputation and one-hot encoding with rare-category grouping "
        "and safe handling of unseen categories.",
        "- Model features: " + ", ".join(f"`{c}`" for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES) + ".",
        "- Excluded: " + ", ".join(f"`{c}` ({why})" for c, why in EXCLUDED_COLUMNS.items()) + ".",
        "- Because of class imbalance, models are compared on ROC-AUC and average precision, not accuracy.",
        "",
    ]
    EDA_REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"EDA: {len(figures)} figures -> reports/figures/, report -> reports/{EDA_REPORT.name}")


if __name__ == "__main__":
    main()
