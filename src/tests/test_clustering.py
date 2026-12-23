from __future__ import annotations

import numpy as np
import pandas as pd

from src.clustering.hierarchical import run_hierarchical_clustering
from src.clustering.kmeans import evaluate_kmeans_range, fit_final_kmeans
from src.data.cleaning import EXPECTED_FEATURE_COLUMNS
from src.preprocess.scaling import scale_features


def _make_clustered_synthetic_df(n_per_cluster: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    centers = [0.0, 5.0, 10.0, 15.0]
    frames = []
    for c in centers:
        block = rng.normal(loc=c, scale=0.4, size=(n_per_cluster, len(EXPECTED_FEATURE_COLUMNS)))
        frames.append(pd.DataFrame(np.abs(block), columns=EXPECTED_FEATURE_COLUMNS))
    cleaned_df = pd.concat(frames, ignore_index=True)
    scaled_df, _, _ = scale_features(cleaned_df)
    return cleaned_df, scaled_df


def test_kmeans_range_and_final_fit() -> None:
    cleaned_df, scaled_df = _make_clustered_synthetic_df(25)
    eval_res = evaluate_kmeans_range(scaled_df, k_min=2, k_max=6, random_state=42)

    assert len(eval_res.metrics) == 5
    assert eval_res.best_silhouette_k == 4
    assert 2 <= eval_res.elbow_k <= 6

    km_res = fit_final_kmeans(scaled_df, cleaned_df, k=4, random_state=42)
    assert km_res.k == 4
    assert len(km_res.labels) == len(cleaned_df)
    assert km_res.profile_raw_means.shape == (4, 17)
    assert len(km_res.personas) == 4


def test_hierarchical_clustering_matches_kmeans_on_separated_blobs() -> None:
    cleaned_df, scaled_df = _make_clustered_synthetic_df(25)
    km_res = fit_final_kmeans(scaled_df, cleaned_df, k=4, random_state=42)
    hier_res = run_hierarchical_clustering(
        scaled_df,
        cleaned_df,
        kmeans_labels=km_res.labels,
        n_clusters=4,
        sample_size=60,
        random_state=42,
    )

    assert hier_res.sample_size == 60
    assert hier_res.crosstab.shape == (4, 4)
    assert hier_res.aligned_agreement_pct >= 95.0
    assert hier_res.adjusted_rand_index >= 0.9
