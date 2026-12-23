from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common.errors import TransformError
from src.data.cleaning import EXPECTED_FEATURE_COLUMNS
from src.preprocess.scaling import scale_features


def _make_clean_df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame({col: rng.uniform(1.0, 1000.0, size=n) for col in EXPECTED_FEATURE_COLUMNS})


def test_scale_features_zero_mean_unit_std() -> None:
    df = _make_clean_df(60)
    scaled_df, scaler, summary = scale_features(df)

    assert scaled_df.shape == df.shape
    assert summary.max_abs_scaled_mean < 1e-12
    assert summary.max_abs_scaled_std_error < 1e-12
    assert hasattr(scaler, "mean_")


def test_scale_features_rejects_nan() -> None:
    df = _make_clean_df(20)
    df.loc[0, "BALANCE"] = np.nan
    with pytest.raises(TransformError):
        scale_features(df)
