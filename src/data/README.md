# Data Audit & Exploratory Data Analysis (`src.data`)

[Root](../../README.md) · **Data** · [Preprocess](../preprocess/README.md) · [Clustering](../clustering/README.md) · [Common](../common/README.md)

## Dataset Overview

- **Source:** [Kaggle — Credit Card Dataset for Clustering (`arjunbhasin2013/ccdata`)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)
- **Raw Shape:** `8,950` rows × `18` columns
- **Cleaned Shape:** `8,950` rows × `17` numeric features
- **Identifier Dropped:** `CUST_ID` (`Yes` — unique customer key, non-informative for distance-based clustering)
- **Duplicate Rows Removed:** `0`
- **Infinite Values Found:** `0`
- **Missing Values Remaining:** `0`

## Missing-Value Handling Strategy

| Column | Missing Count | Missing % | Imputation Strategy |
| --- | ---: | ---: | --- |
| `CREDIT_LIMIT` | `1` | `0.01%` | Median (`3,000.0000`) |
| `MINIMUM_PAYMENTS` | `313` | `3.50%` | Median (`312.3439`) |

**Rationale:** Both `MINIMUM_PAYMENTS` and `CREDIT_LIMIT` exhibit strong right skew and heavy upper tails. Dropping rows would discard ~3.5% of active cardholders (many of whom have `PAYMENTS = 0` and therefore no recorded minimum payment). **Median imputation** preserves all customer records while avoiding upward distortion from extreme high-limit or high-balance outliers.

## Feature Summary Statistics (`8,950` Active Cardholders)

| Feature | Mean | Median | Std Dev | Min | Max | Skewness | IQR Outliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BALANCE` | `1,564.47` | `873.39` | `2,081.53` | `0.00` | `19,043.14` | `2.39` | `695` |
| `BALANCE_FREQUENCY` | `0.88` | `1.00` | `0.24` | `0.00` | `1.00` | `-2.02` | `1,493` |
| `PURCHASES` | `1,003.20` | `361.28` | `2,136.63` | `0.00` | `49,039.57` | `8.14` | `808` |
| `ONEOFF_PURCHASES` | `592.44` | `38.00` | `1,659.89` | `0.00` | `40,761.25` | `10.05` | `1,013` |
| `INSTALLMENTS_PURCHASES` | `411.07` | `89.00` | `904.34` | `0.00` | `22,500.00` | `7.30` | `867` |
| `CASH_ADVANCE` | `978.87` | `0.00` | `2,097.16` | `0.00` | `47,137.21` | `5.17` | `1,030` |
| `PURCHASES_FREQUENCY` | `0.49` | `0.50` | `0.40` | `0.00` | `1.00` | `0.06` | `0` |
| `ONEOFF_PURCHASES_FREQUENCY` | `0.20` | `0.08` | `0.30` | `0.00` | `1.00` | `1.54` | `782` |
| `PURCHASES_INSTALLMENTS_FREQUENCY` | `0.36` | `0.17` | `0.40` | `0.00` | `1.00` | `0.51` | `0` |
| `CASH_ADVANCE_FREQUENCY` | `0.14` | `0.00` | `0.20` | `0.00` | `1.50` | `1.83` | `525` |
| `CASH_ADVANCE_TRX` | `3.25` | `0.00` | `6.82` | `0.00` | `123.00` | `5.72` | `804` |
| `PURCHASES_TRX` | `14.71` | `7.00` | `24.86` | `0.00` | `358.00` | `4.63` | `766` |
| `CREDIT_LIMIT` | `4,494.28` | `3,000.00` | `3,638.65` | `50.00` | `30,000.00` | `1.52` | `248` |
| `PAYMENTS` | `1,733.14` | `856.90` | `2,895.06` | `0.00` | `50,721.48` | `5.91` | `808` |
| `MINIMUM_PAYMENTS` | `844.91` | `312.34` | `2,332.79` | `0.02` | `76,406.21` | `13.85` | `909` |
| `PRC_FULL_PAYMENT` | `0.15` | `0.00` | `0.29` | `0.00` | `1.00` | `1.94` | `1,474` |
| `TENURE` | `11.52` | `12.00` | `1.34` | `6.00` | `12.00` | `-2.94` | `1,366` |

> **Scale Disparity Observation:** Monetary features (`BALANCE`, `PURCHASES`, `CASH_ADVANCE`, `CREDIT_LIMIT`, `PAYMENTS`) span `0` to `50,000+`, whereas frequency ratios (`BALANCE_FREQUENCY`, `PURCHASES_FREQUENCY`, `PRC_FULL_PAYMENT`) lie in `[0, 1]`. This 4–5 order-of-magnitude gap makes `StandardScaler` mandatory before Euclidean clustering.

## Top Feature Correlations

| Feature A | Feature B | Pearson `r` |
| --- | --- | ---: |
| `PURCHASES` | `ONEOFF_PURCHASES` | `+0.9168` |
| `PURCHASES_FREQUENCY` | `PURCHASES_INSTALLMENTS_FREQUENCY` | `+0.8629` |
| `CASH_ADVANCE_FREQUENCY` | `CASH_ADVANCE_TRX` | `+0.7996` |
| `PURCHASES` | `PURCHASES_TRX` | `+0.6896` |
| `PURCHASES` | `INSTALLMENTS_PURCHASES` | `+0.6799` |
| `CASH_ADVANCE` | `CASH_ADVANCE_TRX` | `+0.6565` |
| `CASH_ADVANCE` | `CASH_ADVANCE_FREQUENCY` | `+0.6285` |
| `INSTALLMENTS_PURCHASES` | `PURCHASES_TRX` | `+0.6281` |

## Exploratory Visualizations

### Missing Values Audit

![Missing Values Audit](../assets/missing_values_audit.png)

_Missing value counts and percentages across raw credit card columns before median imputation._

### Key Behavioral Feature Distributions

![Key Behavioral Feature Distributions](../assets/feature_distributions.png)

_Histograms and medians of 8 key credit card behavioral features highlighting right-skewed financial scales._

### Feature Correlation Heatmap

![Feature Correlation Heatmap](../assets/correlation_heatmap.png)

_Pairwise Pearson correlations across all 17 numeric credit card features._
