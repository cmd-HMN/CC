from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.analysis import run_eda
from src.data.cleaning import EXPECTED_FEATURE_COLUMNS, clean_credit_card_data


def _make_synthetic_raw_df(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {"CUST_ID": [f"C{10000 + i}" for i in range(n)]}
    for col in EXPECTED_FEATURE_COLUMNS:
        if "FREQUENCY" in col or col == "PRC_FULL_PAYMENT":
            data[col] = rng.uniform(0.0, 1.0, size=n)
        elif col == "TENURE":
            data[col] = rng.integers(6, 13, size=n)
        else:
            data[col] = rng.uniform(0.0, 5000.0, size=n)
    df = pd.DataFrame(data)
    df.loc[0, "MINIMUM_PAYMENTS"] = np.nan
    df.loc[1, "MINIMUM_PAYMENTS"] = np.nan
    df.loc[2, "CREDIT_LIMIT"] = np.nan
    return df


def test_clean_credit_card_data_drops_id_and_imputes_median() -> None:
    raw = _make_synthetic_raw_df(50)
    cleaned, summary = clean_credit_card_data(raw)

    assert "CUST_ID" not in cleaned.columns
    assert summary.dropped_id_column is True
    assert cleaned.shape == (50, 17)
    assert summary.missing_before == {"CREDIT_LIMIT": 1, "MINIMUM_PAYMENTS": 2}
    assert summary.missing_after == 0
    assert int(cleaned.isna().sum().sum()) == 0


def test_run_eda_returns_stats_and_correlations() -> None:
    raw = _make_synthetic_raw_df(50)
    cleaned, _ = clean_credit_card_data(raw)
    eda = run_eda(cleaned, top_n_corr=5)

    assert len(eda.feature_stats) == 17
    assert eda.correlation_matrix.shape == (17, 17)
    assert len(eda.top_correlations) == 5
