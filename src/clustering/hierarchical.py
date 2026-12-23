from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from src.common.errors import AnalysisError
from src.common.validation import require_non_empty


@dataclass(frozen=True)
class HierarchicalResult:
    n_clusters: int
    sample_size: int
    linkage_matrix: np.ndarray
    dendrogram_cut_threshold: float
    labels: np.ndarray
    silhouette: float
    fit_time_s: float
    crosstab: pd.DataFrame
    adjusted_rand_index: float
    normalized_mutual_info: float
    aligned_agreement_pct: float
    profile_raw_means: pd.DataFrame


def run_hierarchical_clustering(
    scaled_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    kmeans_labels: np.ndarray,
    n_clusters: int,
    sample_size: int = 300,
    random_state: int = 42,
    linkage_method: str = "ward",
) -> HierarchicalResult:
    require_non_empty(scaled_df, name="scaled credit card dataset")
    if len(scaled_df) != len(kmeans_labels):
        raise AnalysisError("scaled_df and kmeans_labels must have equal length.")

    effective_sample = min(sample_size, len(scaled_df))
    sample_df = scaled_df.sample(n=effective_sample, random_state=random_state)
    z_matrix = linkage(sample_df.to_numpy(dtype=float), method=linkage_method)

    merge_heights = z_matrix[:, 2]
    if n_clusters >= 2 and len(merge_heights) >= n_clusters:
        upper = float(merge_heights[-(n_clusters - 1)])
        lower = float(merge_heights[-n_clusters])
        cut_threshold = 0.5 * (upper + lower)
    else:
        cut_threshold = float(merge_heights[-1]) * 0.7

    x = scaled_df.to_numpy(dtype=float)
    t0 = time.perf_counter()
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
    agg_labels = agg.fit_predict(x)
    elapsed = time.perf_counter() - t0
    sil = float(silhouette_score(x, agg_labels))

    crosstab = pd.crosstab(
        pd.Series(kmeans_labels, name="KMeans_Cluster"),
        pd.Series(agg_labels, name="Hierarchical_Cluster"),
    )

    ari = float(adjusted_rand_score(kmeans_labels, agg_labels))
    nmi = float(normalized_mutual_info_score(kmeans_labels, agg_labels))

    cost = -crosstab.to_numpy(dtype=float)
    row_ind, col_ind = linear_sum_assignment(cost)
    matched = float(crosstab.to_numpy(dtype=float)[row_ind, col_ind].sum())
    aligned_agreement_pct = 100.0 * matched / len(scaled_df)

    raw_with_label = cleaned_df.copy()
    raw_with_label["Cluster"] = agg_labels
    profile_raw = raw_with_label.groupby("Cluster").mean(numeric_only=True)

    return HierarchicalResult(
        n_clusters=n_clusters,
        sample_size=effective_sample,
        linkage_matrix=z_matrix,
        dendrogram_cut_threshold=cut_threshold,
        labels=agg_labels,
        silhouette=sil,
        fit_time_s=elapsed,
        crosstab=crosstab,
        adjusted_rand_index=ari,
        normalized_mutual_info=nmi,
        aligned_agreement_pct=aligned_agreement_pct,
        profile_raw_means=profile_raw,
    )
