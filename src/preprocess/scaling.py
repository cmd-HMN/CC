from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.common.errors import TransformError
from src.common.validation import require_non_empty


@dataclass(frozen=True)
class FeatureScaleComparison:
    feature: str
    raw_mean: float
    raw_std: float
    raw_min: float
    raw_max: float
    scaled_mean: float
    scaled_std: float


@dataclass(frozen=True)
class ScalingSummary:
    n_rows: int
    n_features: int
    comparisons: list[FeatureScaleComparison]
    max_abs_scaled_mean: float
    max_abs_scaled_std_error: float


def scale_features(
    cleaned_df: pd.DataFrame,
) -> tuple[pd.DataFrame, StandardScaler, ScalingSummary]:
    require_non_empty(cleaned_df, name="cleaned credit card dataset")

    if cleaned_df.isna().any().any():
        raise TransformError("Input dataset contains NaN values; run cleaning before scaling.")

    feature_cols = list(cleaned_df.columns)
    scaler = StandardScaler()
    try:
        scaled_array = scaler.fit_transform(cleaned_df.to_numpy(dtype=float))
    except Exception as exc:
        raise TransformError(f"StandardScaler transformation failed: {exc}") from exc

    scaled_df = pd.DataFrame(scaled_array, columns=feature_cols, index=cleaned_df.index)

    comparisons: list[FeatureScaleComparison] = []
    for col in feature_cols:
        raw_s = cleaned_df[col].astype(float)
        sc_s = scaled_df[col].astype(float)
        comparisons.append(
            FeatureScaleComparison(
                feature=col,
                raw_mean=float(raw_s.mean()),
                raw_std=float(raw_s.std(ddof=0)),
                raw_min=float(raw_s.min()),
                raw_max=float(raw_s.max()),
                scaled_mean=float(sc_s.mean()),
                scaled_std=float(sc_s.std(ddof=0)),
            )
        )

    max_abs_mean = max(abs(c.scaled_mean) for c in comparisons)
    max_abs_std_err = max(abs(c.scaled_std - 1.0) for c in comparisons)
    if not np.isfinite(max_abs_mean) or not np.isfinite(max_abs_std_err):
        raise TransformError("Non-finite values produced during StandardScaler transformation.")

    summary = ScalingSummary(
        n_rows=len(scaled_df),
        n_features=len(feature_cols),
        comparisons=comparisons,
        max_abs_scaled_mean=max_abs_mean,
        max_abs_scaled_std_error=max_abs_std_err,
    )
    return scaled_df, scaler, summary
