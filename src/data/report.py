from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.io import write_text_file
from src.common.plotting import PlotArtifact, PlotSpec, draw_heatmap, finish_plot, run_plot_jobs
from src.data.analysis import EDAResult
from src.data.cleaning import CleaningSummary

KEY_DIST_FEATURES: tuple[str, ...] = (
    "BALANCE",
    "PURCHASES",
    "CASH_ADVANCE",
    "CREDIT_LIMIT",
    "PAYMENTS",
    "MINIMUM_PAYMENTS",
    "PRC_FULL_PAYMENT",
    "TENURE",
)


def _plot_missing_values(summary: CleaningSummary, output_dir: Path, spec: PlotSpec) -> PlotArtifact:
    fig, ax = plt.subplots(figsize=(8, 4))
    if summary.missing_before:
        cols = list(summary.missing_before.keys())
        counts = [summary.missing_before[c] for c in cols]
        pcts = [100.0 * c / summary.raw_rows for c in counts]
        y_pos = np.arange(len(cols))
        bars = ax.barh(y_pos, counts, color=["#e11d48", "#f59e0b"][: len(cols)], edgecolor="#1f2937")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(cols, fontsize=10)
        ax.set_xlabel("Missing Row Count")
        ax.set_title("Missing Values Before Median Imputation", fontsize=12, fontweight="bold")
        for bar, cnt, pct in zip(bars, counts, pcts, strict=True):
            ax.text(
                bar.get_width() + max(counts) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{cnt:,} ({pct:.2f}%)",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xlim(0, max(counts) * 1.25)
    else:
        ax.text(0.5, 0.5, "No Missing Values Found", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return finish_plot(spec, fig, output_dir)


def _plot_feature_distributions(df: pd.DataFrame, output_dir: Path, spec: PlotSpec) -> PlotArtifact:
    cols = [c for c in KEY_DIST_FEATURES if c in df.columns]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes_flat = axes.ravel()
    for ax, col in zip(axes_flat, cols, strict=False):
        series = df[col].astype(float)
        ax.hist(series, bins=35, color="#2563eb", alpha=0.8, edgecolor="white", linewidth=0.4)
        median_val = float(series.median())
        ax.axvline(median_val, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Median: {median_val:,.1f}")
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    for ax in axes_flat[len(cols) :]:
        ax.set_visible(False)
    fig.suptitle("Key Behavioral Feature Distributions (Cleaned Dataset)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return finish_plot(spec, fig, output_dir)


def _plot_correlation_heatmap(eda: EDAResult, output_dir: Path, spec: PlotSpec) -> PlotArtifact:
    corr = eda.correlation_matrix
    fig, ax = plt.subplots(figsize=(13, 11))
    im = draw_heatmap(
        ax=ax,
        matrix=corr.to_numpy(dtype=float),
        x_labels=list(corr.columns),
        y_labels=list(corr.index),
        title="Pearson Correlation Matrix — 17 Credit Card Behavioral Features",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    fig.tight_layout()
    return finish_plot(spec, fig, output_dir)


def generate_eda_plots(
    cleaned_df: pd.DataFrame,
    summary: CleaningSummary,
    eda: EDAResult,
    assets_dir: Path,
) -> list[PlotArtifact]:
    specs = [
        PlotSpec(
            plot_id="missing_values_audit",
            filename="missing_values_audit.png",
            title="Missing Values Audit",
            caption="Missing value counts and percentages across raw credit card columns before median imputation.",
        ),
        PlotSpec(
            plot_id="feature_distributions",
            filename="feature_distributions.png",
            title="Key Behavioral Feature Distributions",
            caption="Histograms and medians of 8 key credit card behavioral features highlighting right-skewed financial scales.",
        ),
        PlotSpec(
            plot_id="correlation_heatmap",
            filename="correlation_heatmap.png",
            title="Feature Correlation Heatmap",
            caption="Pairwise Pearson correlations across all 17 numeric credit card features.",
        ),
    ]
    jobs = [
        (specs[0], lambda: _plot_missing_values(summary, assets_dir, specs[0])),
        (specs[1], lambda: _plot_feature_distributions(cleaned_df, assets_dir, specs[1])),
        (specs[2], lambda: _plot_correlation_heatmap(eda, assets_dir, specs[2])),
    ]
    return run_plot_jobs(jobs)


def write_data_readme(
    summary: CleaningSummary,
    eda: EDAResult,
    artifacts: list[PlotArtifact],
    output_path: Path,
) -> Path:
    missing_rows = "\n".join(
        f"| `{col}` | `{cnt:,}` | `{100.0 * cnt / summary.raw_rows:.2f}%` | Median (`{summary.imputed_medians[col]:,.4f}`) |"
        for col, cnt in summary.missing_before.items()
    ) or "| _None_ | `0` | `0.00%` | N/A |"

    stats_rows = "\n".join(
        f"| `{s.feature}` | `{s.mean:,.2f}` | `{s.median:,.2f}` | `{s.std:,.2f}` | `{s.min_val:,.2f}` | `{s.max_val:,.2f}` | `{s.skewness:.2f}` | `{s.iqr_outliers:,}` |"
        for s in eda.feature_stats
    )

    corr_rows = "\n".join(
        f"| `{p.feature_a}` | `{p.feature_b}` | `{p.pearson_r:+.4f}` |"
        for p in eda.top_correlations
    )

    plot_sections = "\n\n".join(
        f"### {art.title}\n\n![{art.title}](../assets/{art.path.name})\n\n_{art.caption}_"
        for art in artifacts
        if art.generated and art.path is not None
    )

    content = f"""# Data Audit & Exploratory Data Analysis (`src.data`)

[Root](../../README.md) · **Data** · [Preprocess](../preprocess/README.md) · [Clustering](../clustering/README.md) · [Common](../common/README.md)

## Dataset Overview

- **Source:** [Kaggle — Credit Card Dataset for Clustering (`arjunbhasin2013/ccdata`)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)
- **Raw Shape:** `{summary.raw_rows:,}` rows × `{summary.raw_cols}` columns
- **Cleaned Shape:** `{summary.cleaned_rows:,}` rows × `{summary.cleaned_cols}` numeric features
- **Identifier Dropped:** `CUST_ID` (`{"Yes" if summary.dropped_id_column else "No"}` — unique customer key, non-informative for distance-based clustering)
- **Duplicate Rows Removed:** `{summary.duplicates_removed:,}`
- **Infinite Values Found:** `{summary.inf_values_found:,}`
- **Missing Values Remaining:** `{summary.missing_after:,}`

## Missing-Value Handling Strategy

| Column | Missing Count | Missing % | Imputation Strategy |
| --- | ---: | ---: | --- |
{missing_rows}

**Rationale:** Both `MINIMUM_PAYMENTS` and `CREDIT_LIMIT` exhibit strong right skew and heavy upper tails. Dropping rows would discard ~3.5% of active cardholders (many of whom have `PAYMENTS = 0` and therefore no recorded minimum payment). **Median imputation** preserves all customer records while avoiding upward distortion from extreme high-limit or high-balance outliers.

## Feature Summary Statistics (`{summary.cleaned_rows:,}` Active Cardholders)

| Feature | Mean | Median | Std Dev | Min | Max | Skewness | IQR Outliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{stats_rows}

> **Scale Disparity Observation:** Monetary features (`BALANCE`, `PURCHASES`, `CASH_ADVANCE`, `CREDIT_LIMIT`, `PAYMENTS`) span `0` to `50,000+`, whereas frequency ratios (`BALANCE_FREQUENCY`, `PURCHASES_FREQUENCY`, `PRC_FULL_PAYMENT`) lie in `[0, 1]`. This 4–5 order-of-magnitude gap makes `StandardScaler` mandatory before Euclidean clustering.

## Top Feature Correlations

| Feature A | Feature B | Pearson `r` |
| --- | --- | ---: |
{corr_rows}

## Exploratory Visualizations

{plot_sections}
"""
    return write_text_file(content, output_path)
