<div align="center">

# Credit Card Customer Segmentation

**Unsupervised learning & banking customer segmentation — data auditing, `StandardScaler` preprocessing, K-Means (`k = 2..10`), Agglomerative Hierarchical Clustering, and business persona profiling.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests: Passing](https://img.shields.io/badge/tests-9%20passed-brightgreen.svg)](#testing)
[![Model: Saved](https://img.shields.io/badge/model-kmeans__model.joblib-blue.svg)](#results)

**[More About This Project](#more-about-this-project)** |
**[Installation](#installation)** |
**[Getting Started](#getting-started)** |
**[Results](#results)** |
**[CLI Reference](#cli-reference)** |
**[Exit Codes](#exit-codes)** |
**[Testing](#testing)** |
**[License](#license)**

**Root** · [Data](src/data/README.md) · [Preprocess](src/preprocess/README.md) · [Clustering](src/clustering/README.md) · [Common](src/common/README.md) · [Comparison Report](reports/clustering_comparison_report.md)

</div>

---

Credit Card Customer Segmentation is a modular Python project built on the [Kaggle Credit Card Dataset for Clustering (`arjunbhasin2013/ccdata`)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) (`8,950` active credit card holders over 6 months across `18` behavioral columns) providing:

- Reproducible dataset download, identifier removal (`CUST_ID`), missing-value auditing & median imputation (`MINIMUM_PAYMENTS`, `CREDIT_LIMIT`), and EDA charts.
- `StandardScaler` feature normalization (`models/scaler.joblib`) with full statistical verification (`max|μ| < 1e-15`, `max|σ - 1| < 1e-15`).
- End-to-end **K-Means Clustering** (`k = 2..10`, Elbow Curve, Silhouette Score, standardized cluster profile heatmap, business personas) and **Agglomerative Hierarchical Clustering** (`scipy` 300-row Ward dendrogram with labeled cut line, `scikit-learn` full-dataset clustering, `pd.crosstab` agreement analysis, and executive comparison report).

## More About This Project

| Resource | Description |
| --- | --- |
| [Executed Week 4 Notebook](notebooks/week4_clustering.ipynb) | End-to-end executed Jupyter notebook covering Part 1 & Part 2 with all outputs and plots visible |
| [Data Audit & EDA Report](src/data/README.md) | Missing-value audit, median imputation justification, feature summary stats, and EDA visualizations |
| [Preprocessing & Scaling Guide](src/preprocess/README.md) | Before/after `StandardScaler` table and explanation of why scaling is mandatory for clustering |
| [Clustering Pipeline & Results](src/clustering/README.md) | K-Means (`k = 2..10`) metrics, cluster profiles, Ward dendrogram, crosstab, and 2D PCA projections |
| [Clustering Comparison Report](reports/clustering_comparison_report.md) | Business persona interpretation, K-Means vs. Hierarchical evaluation, and production recommendation |
| [LinkedIn Post Draft](reports/linkedin_post.md) | Ready-to-publish LinkedIn post highlighting the cluster heatmap, business value, and key learnings |
| [Common Utilities](src/common/README.md) | Shared IO, typed error codes, validation guards, and headless Matplotlib plotting |

---

## Installation

### Prerequisites

- Python `3.12` or higher
- `uv` (recommended) or `pip`

### Using `uv`

```bash
uv sync
```

### Using `venv` and `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Getting Started

Run the complete end-to-end pipeline — download & clean the dataset, scale features with `StandardScaler`, run K-Means (`k = 2..10`) + Hierarchical Clustering, and generate all charts, models, and markdown reports:

```bash
uv run cc-segment data download
uv run cc-segment data run
uv run cc-segment preprocess run
uv run cc-segment clustering run
```

---

## Results

### Data Quality & Preprocessing Audit (`data/raw/CC GENERAL.csv`, `8,950` rows × `18` cols)

1. **Identifier Dropped (`CUST_ID`):** Removed non-behavioral customer ID column (`18` → `17` numeric behavioral features).
2. **Missing Values Imputed (Median):** `MINIMUM_PAYMENTS` (`313` rows / `3.50%`, median `312.34`) and `CREDIT_LIMIT` (`1` row / `0.01%`, median `3,000.00`) imputed via median to preserve all `8,950` active cardholders without upper-tail outlier distortion. `0` duplicates and `0` missing values remain.
3. **Mandatory Feature Scaling (`StandardScaler`):** Normalized all `17` features from dollar magnitudes (`0`–`50,721`) and frequency ratios (`0`–`1`) to `μ = 0, σ = 1` (`models/scaler.joblib`) so Euclidean distances are not dominated by monetary scale.

### Part 1 — K-Means Evaluation (`k = 2` to `10`, `random_state=42`)

| `k` | Inertia (WCSS) | Silhouette Score | Fit Time |
| --- | ---: | ---: | ---: |
| `2` | `127,784.53` | `0.2100` | `0.088s` |
| `3` | `111,975.04` | **`0.2510`** | `0.050s` |
| **`4` (Selected Elbow)** | **`99,061.94`** | `0.1977` | `0.074s` |
| `5` | `91,490.50` | `0.1931` | `0.054s` |
| `6` | `84,826.59` | `0.2029` | `0.048s` |
| `7` | `79,856.16` | `0.2077` | `0.091s` |
| `8` | `74,484.88` | `0.2217` | `0.055s` |
| `9` | `69,828.70` | `0.2260` | `0.104s` |
| `10` | `66,466.41` | `0.2204` | `0.108s` |

- **Elbow vs. Silhouette:** The Elbow Curve bends clearly at **`k = 4`**, while Silhouette peaks at `k = 3` (`0.2510`). Selecting **`k = 4`** isolates high-spending VIP customers from everyday shoppers, yielding four distinct, actionable banking personas saved to [`models/kmeans_model.joblib`](models/kmeans_model.joblib).

### Customer Segment Profiles (`k = 4`)

| Cluster | Business Persona | Customers | Avg Balance | Avg Purchases | Avg Cash Advance | Avg Credit Limit | Full Payment % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Cluster 0` | **Low-Activity / Frugal Cardholders** | `3,977` (`44.4%`) | `$1,013` | `$270` | `$597` | `$3,279` | `8.0%` |
| `Cluster 1` | **VIP / High-Value Big Spenders** | `409` (`4.6%`) | `$3,551` | `$7,682` | `$654` | `$9,697` | `28.6%` |
| `Cluster 2` | **Cash-Advance & High-Balance Revolvers** | `1,197` (`13.4%`) | `$4,602` | `$502` | `$4,522` | `$7,546` | `3.5%` |
| `Cluster 3` | **Frequent Everyday / Installment Shoppers** | `3,367` (`37.6%`) | `$895` | `$1,236` | `$211` | `$4,213` | `26.9%` |

![Cluster Feature Profile Heatmap](src/assets/cluster_profile_heatmap.png)

### Part 2 — Hierarchical Clustering vs. K-Means (`k = 4`)

| Metric | K-Means (`k = 4`) | Agglomerative Ward (`k = 4`) |
| --- | ---: | ---: |
| **Silhouette Score** | **`0.1977`** | `0.1598` |
| **Full-Dataset Fit Time (`8,950` rows)** | **`0.089s`** | `3.458s` |
| **300-Row Dendrogram Cut Threshold** | N/A | `Ward distance = 25.87` |
| **Aligned Agreement (`pd.crosstab`)** | — | **`78.9%`** (`ARI = 0.4831`, `NMI = 0.4703`) |

- **Production Recommendation:** Deploy **K-Means (`k = 4`)** for live banking segmentation (higher cohesion, linear `O(n·k·d)` scalability, and native `.predict()` scoring for new accounts), using Ward Hierarchical Clustering on samples during offline exploratory discovery. See the full [Comparison Report](reports/clustering_comparison_report.md).

---

## CLI Reference

Run `uv run cc-segment --help` or `uv run python -m src.<module>`.

| Module | Commands | Description |
| --- | --- | --- |
| `src.data` | `download`, `run` | Download Kaggle dataset, drop `CUST_ID`, median-impute missing values, generate EDA charts & `src/data/README.md` |
| `src.preprocess` | `run` | Fit `StandardScaler`, save `data/processed/scaled_features.csv`, `models/scaler.joblib`, and `src/preprocess/README.md` |
| `src.clustering` | `run` | Evaluate K-Means (`k=2..10`), run Ward Hierarchical Clustering & 300-row dendrogram, save charts, `models/kmeans_model.joblib`, and reports |

---

## Exit Codes

| Code | Error Class | Meaning |
| --- | --- | --- |
| `0` | `EXIT_SUCCESS` | Pipeline completed successfully |
| `2` | `InvalidArgumentError` | Invalid CLI or function argument |
| `3` | `InputNotFoundError` | Input file or directory not found |
| `4` | `EmptyDataError` | Input dataset is empty or has no remaining rows |
| `5` | `MalformedDataError` | Input file is malformed or unsupported |
| `6` | `MissingColumnError` | Required column is missing from dataset |
| `7` | `AnalysisError` | Statistical or clustering analysis failed |
| `8` | `ReportWriteError` | Failed to write output or create directory |
| `9` | `TransformError` | Preprocessing or feature transformation failed |
| `99` | `EXIT_UNEXPECTED` | Unexpected unhandled error |

---

## Testing

All tests use deterministic synthetic fixtures and run completely offline:

```bash
uv run python -m pytest src/tests -v
```

---

## License

This project is MIT-licensed, as found in the [LICENSE](LICENSE) file.
