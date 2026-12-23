from __future__ import annotations

from pathlib import Path

from src.common.io import write_text_file
from src.preprocess.scaling import ScalingSummary


def write_preprocess_readme(summary: ScalingSummary, output_path: Path) -> Path:
    rows = "\n".join(
        f"| `{c.feature}` | `{c.raw_mean:,.2f}` | `{c.raw_std:,.2f}` | `{c.raw_min:,.2f}` – `{c.raw_max:,.2f}` | `{c.scaled_mean:+.4f}` | `{c.scaled_std:.4f}` |"
        for c in summary.comparisons
    )

    content = f"""# Preprocessing & Feature Scaling (`src.preprocess`)

[Root](../../README.md) · [Data](../data/README.md) · **Preprocess** · [Clustering](../clustering/README.md) · [Common](../common/README.md)

## Overview

- **Rows Scaled:** `{summary.n_rows:,}`
- **Features Scaled:** `{summary.n_features}` numeric behavioral attributes
- **Scaler:** `sklearn.preprocessing.StandardScaler` (`z = (x - μ) / σ`)
- **Post-Scaling Verification:** `max(|μ_scaled|) = {summary.max_abs_scaled_mean:.2e}`, `max(|σ_scaled - 1|) = {summary.max_abs_scaled_std_error:.2e}`
- **Artifacts Saved:** `data/processed/scaled_features.csv` and `models/scaler.joblib`

## Why Feature Scaling Is Mandatory for Clustering

Both **K-Means** and **Agglomerative Hierarchical Clustering (Ward linkage)** partition observations by minimizing **Euclidean distance** (`d(x, y) = √Σ(x_i - y_i)²`):

1. **Variance Dominance Without Scaling:** In the raw credit card dataset, monetary features (`CREDIT_LIMIT` up to `$30,000`, `PAYMENTS` up to `$50,721`, `PURCHASES` up to `$49,040`) have standard deviations in the thousands, whereas behavioral ratio features (`PURCHASES_FREQUENCY`, `PRC_FULL_PAYMENT`, `CASH_ADVANCE_FREQUENCY`) are bounded in `[0, 1]`. Without scaling, Euclidean distance is dominated almost entirely by dollar-denominated columns while frequency and full-payment signals contribute less than `0.01%` to centroid updates.
2. **Distorted Centroids & Merge Heights:** Unscaled features collapse K-Means into a crude 1D binning by credit limit/payments and skew Ward linkage merge distances in the dendrogram.
3. **Equal Behavioral Weighting:** `StandardScaler` transforms every feature to `mean = 0` and `std = 1`, ensuring that a 1-standard-deviation difference in purchase frequency carries the exact same geometric weight as a 1-standard-deviation difference in balance or credit limit.

## Before vs. After `StandardScaler` Comparison

| Feature | Raw Mean | Raw Std | Raw Range | Scaled Mean | Scaled Std |
| --- | ---: | ---: | --- | ---: | ---: |
{rows}
"""
    return write_text_file(content, output_path)
