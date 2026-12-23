# Clustering Pipeline & Results (`src.clustering`)

[Root](../../README.md) · [Data](../data/README.md) · [Preprocess](../preprocess/README.md) · **Clustering** · [Common](../common/README.md)

## K-Means Evaluation (`k = 2` to `10`, `random_state=42`)

| `k` | Inertia (WCSS) | Silhouette Score | Fit Time |
| --- | ---: | ---: | ---: |
| `2` | `127,784.53` | `0.2100` | `0.088s` |
| `3` | `111,975.04` | `0.2510` | `0.050s` |
| `4` **(Selected)** | `99,061.94` | `0.1977` | `0.074s` |
| `5` | `91,490.50` | `0.1931` | `0.054s` |
| `6` | `84,826.59` | `0.2029` | `0.048s` |
| `7` | `79,856.16` | `0.2077` | `0.091s` |
| `8` | `74,484.88` | `0.2217` | `0.055s` |
| `9` | `69,828.70` | `0.2260` | `0.104s` |
| `10` | `66,466.41` | `0.2204` | `0.108s` |

- **Elbow vs. Silhouette Assessment:** The Elbow Method identifies `k = 4` and the Silhouette Score peaks at `k = 3` (`0.2510`). Selecting `k = 4` balances compact within-cluster variance (elbow inflection) with actionable, distinct banking personas.

## Business Cluster Profiles (`k = 4`)

| Cluster | Business Segment | Customers | Behavioral Summary |
| --- | --- | ---: | --- |
| `Cluster 0` | **Low-Activity / Frugal Cardholders** | `3,977` (`44.4%`) | Lowest purchase volume ($270) and purchase frequency (0.17), modest balances ($1,013), and lower credit limits ($3,279). |
| `Cluster 1` | **VIP / High-Value Big Spenders** | `409` (`4.6%`) | Highest purchase volume ($7,682 avg), high credit limit ($9,697), and strong payment volume ($7,289). Active across both one-off and installment purchases. |
| `Cluster 2` | **Cash-Advance & High-Balance Revolvers** | `1,197` (`13.4%`) | Heavy reliance on cash advances ($4,522 avg, 14.3 trx), elevated balance ($4,602), and very low full-payment rate (3.5%). |
| `Cluster 3` | **Frequent Everyday / Installment Shoppers** | `3,367` (`37.6%`) | Consistent retail spenders (purchase frequency 0.89, installment frequency 0.71) with moderate balances ($895) and higher full-payment discipline (26.9%). |

### Key Feature Means per Cluster (Raw Scale)

| Cluster | BALANCE | PURCHASES | ONEOFF_PURCHASES | INSTALLMENTS_PURCHASES | CASH_ADVANCE | PURCHASES_FREQUENCY | CREDIT_LIMIT | PAYMENTS | PRC_FULL_PAYMENT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `1,012.66` | `270.04` | `209.94` | `60.37` | `596.51` | `0.17` | `3,278.64` | `974.26` | `0.08` |
| `1` | `3,551.15` | `7,681.62` | `5,095.88` | `2,587.21` | `653.64` | `0.95` | `9,696.94` | `7,288.74` | `0.29` |
| `2` | `4,602.45` | `501.86` | `320.19` | `181.76` | `4,521.51` | `0.29` | `7,546.16` | `3,484.05` | `0.03` |
| `3` | `894.91` | `1,236.18` | `593.97` | `642.48` | `210.57` | `0.89` | `4,213.21` | `1,332.19` | `0.27` |

## Hierarchical Clustering & Cross-Tabulation (`k = 4`)

| Metric | K-Means | Agglomerative (Ward) |
| --- | ---: | ---: |
| Silhouette Score | `0.1977` | `0.1598` |
| Full-Dataset Fit Time | `0.089s` | `3.458s` |
| Dendrogram Sample Size | N/A | `300` rows (cut at `d = 25.87`) |
| Aligned Agreement (`pd.crosstab`) | — | `78.9%` |
| Adjusted Rand Index (ARI) | — | `0.4831` |
| Normalized Mutual Information (NMI) | — | `0.4703` |

### Cross-Tabulation (`pd.crosstab`: K-Means Rows vs. Hierarchical Columns)

| KMeans_Cluster | 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| `0` | `3,667` | `0` | `277` | `33` |
| `1` | `7` | `263` | `6` | `133` |
| `2` | `181` | `4` | `863` | `149` |
| `3` | `1,020` | `33` | `48` | `2,266` |

## Visualizations

### K-Means Elbow Curve

![K-Means Elbow Curve](../assets/elbow_curve.png)

_Within-cluster sum of squares (inertia) across k=2..10 highlighting the optimal elbow point._

### K-Means Silhouette Scores

![K-Means Silhouette Scores](../assets/silhouette_scores.png)

_Mean Silhouette Score across k=2..10 to cross-validate cluster separation against the Elbow Method._

### Cluster Feature Profile Heatmap

![Cluster Feature Profile Heatmap](../assets/cluster_profile_heatmap.png)

_Standardized feature means (z-scores) across all 17 behavioral variables per K-Means customer segment._

### Hierarchical Clustering Dendrogram (300-Row Sample)

![Hierarchical Clustering Dendrogram (300-Row Sample)](../assets/hierarchical_dendrogram.png)

_Ward-linkage dendrogram on a 300-customer random sample with horizontal threshold cut for optimal k._

### K-Means vs. Hierarchical Cross-Tabulation

![K-Means vs. Hierarchical Cross-Tabulation](../assets/kmeans_vs_hierarchical_crosstab.png)

_Customer assignment overlap (pd.crosstab) between K-Means and scikit-learn AgglomerativeClustering._

### 2D PCA Cluster Projection

![2D PCA Cluster Projection](../assets/pca_cluster_projection.png)

_Side-by-side 2D PCA projection comparing K-Means and Ward Agglomerative cluster geometry._
