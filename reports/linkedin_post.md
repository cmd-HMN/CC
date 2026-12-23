# LinkedIn Post Draft — Week 4: Unsupervised Learning & Customer Segmentation

> Attach `src/assets/cluster_profile_heatmap.png` (or `src/assets/elbow_curve.png`) when publishing.

---

How do banks turn raw credit card transactions into targeted marketing and proactive credit-risk management — without a single labeled target column?

This week I built an end-to-end **Unsupervised Learning & Customer Segmentation** pipeline on **8,950 active credit card holders** across **17 behavioral features** (balances, one-off vs. installment purchases, cash advances, credit limits, and payment discipline).

### What the Data Revealed (K-Means, `k = 4`)
After median-imputing missing values (`MINIMUM_PAYMENTS`, `CREDIT_LIMIT`) and standardizing all features with `StandardScaler` (essential so dollar-scale features don't drown out `[0, 1]` purchase frequencies), four clear banking personas emerged:

1. **VIP / High-Value Big Spenders (4.6%)** — `$7,682` avg purchases, `$9,697` credit limit, `95%` purchase frequency. *Action: premium rewards tiers, travel perks, and retention offers.*
2. **Cash-Advance & High-Balance Revolvers (13.4%)** — `$4,602` avg balance, `$4,522` cash advances, only `3.5%` full-payment rate. *Action: proactive credit-risk monitoring and structured repayment plans.*
3. **Frequent Everyday / Installment Shoppers (37.6%)** — `89%` purchase frequency, `71%` installment frequency, `$895` balance, `26.9%` full-payment rate. *Action: cashback categories and 0% APR merchant installment promos.*
4. **Low-Activity / Frugal Cardholders (44.4%)** — `$270` avg purchases, `17%` purchase frequency. *Action: activation campaigns and recurring bill-pay incentives to prevent churn.*

### K-Means vs. Hierarchical Clustering (Ward Linkage)
I also cross-checked K-Means against Agglomerative Hierarchical Clustering (300-row Ward dendrogram + full-dataset `AgglomerativeClustering`):
- **78.9% aligned agreement** (`ARI = 0.483`, `NMI = 0.470`) — strong consensus on core segments.
- **K-Means won for production:** higher Silhouette Score (`0.1977` vs. `0.1598`), **~40× faster** (`0.09s` vs. `3.46s`), linear `O(n·k·d)` scalability, and native `.predict()` for scoring new cardholders in real time.

### Key Takeaway
In unsupervised learning, metrics like Elbow Inertia and Silhouette Score guide the math — **business interpretability makes the model valuable**. Choosing `k = 4` over `k = 3` (highest Silhouette) isolated the rare 4.6% VIP spender cohort that drives disproportionate card revenue.

Full modular pipeline, executed Jupyter notebook, and reports on GitHub:
https://github.com/cmd-HMN/CC

#MachineLearning #DataScience #UnsupervisedLearning #CustomerSegmentation #KMeans #HierarchicalClustering #Python #BankingAnalytics
