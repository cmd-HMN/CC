# Preprocessing & Feature Scaling (`src.preprocess`)

[Root](../../README.md) · [Data](../data/README.md) · **Preprocess** · [Clustering](../clustering/README.md) · [Common](../common/README.md)

## Overview

- **Rows Scaled:** `8,950`
- **Features Scaled:** `17` numeric behavioral attributes
- **Scaler:** `sklearn.preprocessing.StandardScaler` (`z = (x - μ) / σ`)
- **Post-Scaling Verification:** `max(|μ_scaled|) = 2.79e-16`, `max(|σ_scaled - 1|) = 2.22e-16`
- **Artifacts Saved:** `data/processed/scaled_features.csv` and `models/scaler.joblib`

## Why Feature Scaling Is Mandatory for Clustering

Both **K-Means** and **Agglomerative Hierarchical Clustering (Ward linkage)** partition observations by minimizing **Euclidean distance** (`d(x, y) = √Σ(x_i - y_i)²`):

1. **Variance Dominance Without Scaling:** In the raw credit card dataset, monetary features (`CREDIT_LIMIT` up to `$30,000`, `PAYMENTS` up to `$50,721`, `PURCHASES` up to `$49,040`) have standard deviations in the thousands, whereas behavioral ratio features (`PURCHASES_FREQUENCY`, `PRC_FULL_PAYMENT`, `CASH_ADVANCE_FREQUENCY`) are bounded in `[0, 1]`. Without scaling, Euclidean distance is dominated almost entirely by dollar-denominated columns while frequency and full-payment signals contribute less than `0.01%` to centroid updates.
2. **Distorted Centroids & Merge Heights:** Unscaled features collapse K-Means into a crude 1D binning by credit limit/payments and skew Ward linkage merge distances in the dendrogram.
3. **Equal Behavioral Weighting:** `StandardScaler` transforms every feature to `mean = 0` and `std = 1`, ensuring that a 1-standard-deviation difference in purchase frequency carries the exact same geometric weight as a 1-standard-deviation difference in balance or credit limit.

## Before vs. After `StandardScaler` Comparison

| Feature | Raw Mean | Raw Std | Raw Range | Scaled Mean | Scaled Std |
| --- | ---: | ---: | --- | ---: | ---: |
| `BALANCE` | `1,564.47` | `2,081.42` | `0.00` – `19,043.14` | `+0.0000` | `1.0000` |
| `BALANCE_FREQUENCY` | `0.88` | `0.24` | `0.00` – `1.00` | `+0.0000` | `1.0000` |
| `PURCHASES` | `1,003.20` | `2,136.52` | `0.00` – `49,039.57` | `+0.0000` | `1.0000` |
| `ONEOFF_PURCHASES` | `592.44` | `1,659.80` | `0.00` – `40,761.25` | `+0.0000` | `1.0000` |
| `INSTALLMENTS_PURCHASES` | `411.07` | `904.29` | `0.00` – `22,500.00` | `+0.0000` | `1.0000` |
| `CASH_ADVANCE` | `978.87` | `2,097.05` | `0.00` – `47,137.21` | `+0.0000` | `1.0000` |
| `PURCHASES_FREQUENCY` | `0.49` | `0.40` | `0.00` – `1.00` | `-0.0000` | `1.0000` |
| `ONEOFF_PURCHASES_FREQUENCY` | `0.20` | `0.30` | `0.00` – `1.00` | `-0.0000` | `1.0000` |
| `PURCHASES_INSTALLMENTS_FREQUENCY` | `0.36` | `0.40` | `0.00` – `1.00` | `+0.0000` | `1.0000` |
| `CASH_ADVANCE_FREQUENCY` | `0.14` | `0.20` | `0.00` – `1.50` | `+0.0000` | `1.0000` |
| `CASH_ADVANCE_TRX` | `3.25` | `6.82` | `0.00` – `123.00` | `-0.0000` | `1.0000` |
| `PURCHASES_TRX` | `14.71` | `24.86` | `0.00` – `358.00` | `-0.0000` | `1.0000` |
| `CREDIT_LIMIT` | `4,494.28` | `3,638.44` | `50.00` – `30,000.00` | `+0.0000` | `1.0000` |
| `PAYMENTS` | `1,733.14` | `2,894.90` | `0.00` – `50,721.48` | `-0.0000` | `1.0000` |
| `MINIMUM_PAYMENTS` | `844.91` | `2,332.66` | `0.02` – `76,406.21` | `+0.0000` | `1.0000` |
| `PRC_FULL_PAYMENT` | `0.15` | `0.29` | `0.00` – `1.00` | `+0.0000` | `1.0000` |
| `TENURE` | `11.52` | `1.34` | `6.00` – `12.00` | `+0.0000` | `1.0000` |
