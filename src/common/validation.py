from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from src.common.errors import EmptyDataError, MissingColumnError


def require_non_empty(df: pd.DataFrame, name: str = "dataset") -> None:
    if df.empty:
        raise EmptyDataError(f"{name} is empty.")


def require_columns(df: pd.DataFrame, columns: Iterable[str], context: str = "dataset") -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise MissingColumnError(
            f"Missing required column(s) in {context}: {', '.join(missing)}."
        )


def to_float(value: object) -> float:
    return float(str(value))
