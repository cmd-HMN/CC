# Customer Segmentation & Clustering Comparison Report

[Root](../README.md) · [Data Audit](../src/data/README.md) · [Preprocessing](../src/preprocess/README.md) · [Clustering Guide](../src/clustering/README.md)

## 1. Executive Summary

Using `8,950` active credit card holders across `17` standardized behavioral features (`StandardScaler`), we evaluated **K-Means Clustering** (`k = 2..10`) and **Agglomerative Hierarchical Clustering** (Ward linkage, `k = 4`).

- **Optimal `k` Selection:** The Elbow Curve bends clearly at **`k = 4`** (`Inertia = 99,061.94`, `Silhouette = 0.1977`), while the Silhouette Score peaks at `k = 3` (`0.2510`). Choosing `k = 4` avoids over-collapsing distinct spenders into just 2–3 coarse buckets while preserving clean geometric separation.
- **Cross-Algorithm Agreement:** K-Means and Ward Agglomerative Clustering agree on **`78.9%`** of customers under optimal label alignment (`ARI = 0.4831`, `NMI = 0.4703`).
- **Production Recommendation:** **K-Means (`k = 4`)** is recommended for real banking production deployment due to superior cluster cohesion (`Silhouette 0.1977` vs. `0.1598`), `0.09s` vs. `3.46s` runtime (`O(n·k·d)` vs. `O(n²)` memory/time), and native `.predict()` scoring for incoming cardholders.

---

## 2. Business Cluster Interpretation (K-Means, `k = 4`)

### Cluster 0 — Low-Activity / Frugal Cardholders (`3,977` customers, `44.4%`)

- **Behavioral Profile:** Lowest purchase volume ($270) and purchase frequency (0.17), modest balances ($1,013), and lower credit limits ($3,279).
- **Recommended Business Action:** Run activation campaigns (welcome-back spend bonuses, recurring bill-pay incentives) to prevent dormancy/churn.

### Cluster 1 — VIP / High-Value Big Spenders (`409` customers, `4.6%`)

- **Behavioral Profile:** Highest purchase volume ($7,682 avg), high credit limit ($9,697), and strong payment volume ($7,289). Active across both one-off and installment purchases.
- **Recommended Business Action:** Target with premium rewards cards, concierge perks, credit-line upgrades, and retention offers.

### Cluster 2 — Cash-Advance & High-Balance Revolvers (`1,197` customers, `13.4%`)

- **Behavioral Profile:** Heavy reliance on cash advances ($4,522 avg, 14.3 trx), elevated balance ($4,602), and very low full-payment rate (3.5%).
- **Recommended Business Action:** Apply proactive credit-risk monitoring, debt-consolidation plans, and lower-APR structured repayment offers.

### Cluster 3 — Frequent Everyday / Installment Shoppers (`3,367` customers, `37.6%`)

- **Behavioral Profile:** Consistent retail spenders (purchase frequency 0.89, installment frequency 0.71) with moderate balances ($895) and higher full-payment discipline (26.9%).
- **Recommended Business Action:** Promote cashback categories, 0% APR installment merchant partnerships, and loyalty tier accelerators.

---

## 3. K-Means vs. Agglomerative Hierarchical Clustering Comparison

### Quantitative Comparison

| Criterion | K-Means (`k = 4`) | Agglomerative Ward (`k = 4`) |
| --- | --- | --- |
| **Silhouette Score** | **`0.1977`** | `0.1598` |
| **Full-Dataset Runtime (`8,950` rows)** | **`0.089s`** | `3.458s` |
| **Time & Memory Complexity** | `O(n · k · d · iter)` / `O(n · d)` | `O(n² log n)` / `O(n²)` |
| **New-Customer Inference** | Native `model.predict(x_new)` | Requires refitting or nearest-centroid proxy |
| **Hierarchy Visibility** | Flat partition only | Full merge tree (Dendrogram) |

### Cross-Tabulation (`pd.crosstab`)

| KMeans_Cluster | 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| `0` | `3,667` | `0` | `277` | `33` |
| `1` | `7` | `263` | `6` | `133` |
| `2` | `181` | `4` | `863` | `149` |
| `3` | `1,020` | `33` | `48` | `2,266` |

**Agreement Analysis:** Under optimal one-to-one cluster matching, **`78.9%`** of cardholders land in corresponding segments (`ARI = 0.4831`, `NMI = 0.4703`). The strongest consensus appears in the extreme behavioral segments (high-spend VIPs and cash-advance revolvers), while borderline everyday shoppers vs. low-activity cardholders shift slightly at the boundary because Ward's greedy bottom-up merges cannot reassign points once merged, whereas K-Means iteratively refines centroids globally.

---

## 4. Analytical Verdict

1. **Which algorithm produced more meaningful segments?**
   **K-Means** achieved the higher Silhouette Score (`0.1977` vs. `0.1598`). K-Means produces tighter, better-balanced business segments with clearer separation between VIP big spenders, cash-advance revolvers, frequent installment shoppers, and low-activity cardholders.
2. **Which is easier to interpret?**
   - **For exploratory structure discovery:** **Hierarchical Clustering** is more intuitive visually because the **dendrogram** exposes nested sub-segments and lets stakeholders inspect how segments merge at different distance thresholds before fixing `k`.
   - **For executive persona reporting:** **K-Means** is simpler to explain because every segment is directly defined by a crisp prototype centroid (mean customer profile) and Euclidean distance to that centroid.
3. **Which would you recommend for a real business use case and why?**
   **Recommend K-Means (`k = 4`) in production**, paired with **Hierarchical Clustering on a sample during offline discovery**:
   - **Scalability:** Real retail banks serve millions of cardholders; Agglomerative Clustering's `O(n²)` pairwise distance matrix runs out of memory beyond ~50k customers, whereas K-Means (and MiniBatchKMeans) scales linearly to millions of accounts.
   - **Real-Time Scoring:** New applicants and monthly statement refreshes can be assigned immediately via `scaler.transform()` → `kmeans.predict()` without retraining the full portfolio.
   - **Actionability:** Distinct, stable centroids directly map to CRM marketing tiers (rewards upgrades, installment promos, activation campaigns) and credit-risk triggers (cash-advance monitoring).
