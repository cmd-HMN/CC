from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.errors import TransformError
from src.common.validation import require_columns, require_non_empty

ID_COLUMN = "CUST_ID"

EXPECTED_FEATURE_COLUMNS: tuple[str, ...] = (
    "BALANCE",
    "BALANCE_FREQUENCY",
    "PURCHASES",
    "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES",
    "CASH_ADVANCE",
    "PURCHASES_FREQUENCY",
    "ONEOFF_PURCHASES_FREQUENCY",
    "PURCHASES_INSTALLMENTS_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY",
    "CASH_ADVANCE_TRX",
    "PURCHASES_TRX",
    "CREDIT_LIMIT",
    "PAYMENTS",
    "MINIMUM_PAYMENTS",
    "PRC_FULL_PAYMENT",
    "TENURE",
)


@dataclass(frozen=True)
class CleaningSummary:
    raw_rows: int
    raw_cols: int
    cleaned_rows: int
    cleaned_cols: int
    dropped_id_column: bool
    duplicates_removed: int
    inf_values_found: int
    missing_before: dict[str, int]
    imputed_medians: dict[str, float]
    missing_after: int
    dtypes_raw: dict[str, str]


def clean_credit_card_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningSummary]:
    require_non_empty(raw_df, name="raw credit card dataset")
    require_columns(raw_df, EXPECTED_FEATURE_COLUMNS, context="raw credit card dataset")

    df = raw_df.copy()
    raw_rows, raw_cols = df.shape
    dtypes_raw = {col: str(dtype) for col, dtype in df.dtypes.items()}

    dropped_id = False
    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])
        dropped_id = True

    feature_cols = list(EXPECTED_FEATURE_COLUMNS)
    df = df[feature_cols].copy()

    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    numeric_values = df.to_numpy(dtype=float)
    inf_mask = np.isinf(numeric_values)
    inf_values_found = int(inf_mask.sum())
    if inf_values_found > 0:
        df = df.replace([np.inf, -np.inf], np.nan)

    missing_before = {
        col: int(count)
        for col, count in df.isna().sum().items()
        if int(count) > 0
    }

    imputed_medians: dict[str, float] = {}
    for col in missing_before:
        median_val = float(df[col].median())
        if np.isnan(median_val):
            raise TransformError(f"Column '{col}' contains only NaN values; cannot compute median.")
        df[col] = df[col].fillna(median_val)
        imputed_medians[col] = median_val

    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    missing_after = int(df.isna().sum().sum())
    if missing_after != 0:
        raise TransformError(f"Expected 0 missing values after cleaning, found {missing_after}.")

    summary = CleaningSummary(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        cleaned_rows=len(df),
        cleaned_cols=df.shape[1],
        dropped_id_column=dropped_id,
        duplicates_removed=duplicates_removed,
        inf_values_found=inf_values_found,
        missing_before=missing_before,
        imputed_medians=imputed_medians,
        missing_after=missing_after,
        dtypes_raw=dtypes_raw,
    )
    return df, summary
