from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.validation import require_non_empty


@dataclass(frozen=True)
class FeatureStats:
    feature: str
    mean: float
    median: float
    std: float
    min_val: float
    max_val: float
    skewness: float
    iqr_outliers: int


@dataclass(frozen=True)
class CorrelationPair:
    feature_a: str
    feature_b: str
    pearson_r: float


@dataclass(frozen=True)
class EDAResult:
    feature_stats: list[FeatureStats]
    correlation_matrix: pd.DataFrame
    top_correlations: list[CorrelationPair]


def run_eda(df: pd.DataFrame, top_n_corr: int = 8) -> EDAResult:
    require_non_empty(df, name="cleaned credit card dataset")

    stats: list[FeatureStats] = []
    for col in df.columns:
        series = df[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((series < lower) | (series > upper)).sum())
        stats.append(
            FeatureStats(
                feature=col,
                mean=float(series.mean()),
                median=float(series.median()),
                std=float(series.std()),
                min_val=float(series.min()),
                max_val=float(series.max()),
                skewness=float(series.skew()),
                iqr_outliers=outliers,
            )
        )

    corr = df.corr(numeric_only=True)
    pairs: list[CorrelationPair] = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if np.isfinite(val):
                pairs.append(CorrelationPair(feature_a=cols[i], feature_b=cols[j], pearson_r=val))
    pairs.sort(key=lambda p: abs(p.pearson_r), reverse=True)

    return EDAResult(
        feature_stats=stats,
        correlation_matrix=corr,
        top_correlations=pairs[:top_n_corr],
    )
