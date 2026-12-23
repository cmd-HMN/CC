from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common.errors import (
    EmptyDataError,
    InputNotFoundError,
    MissingColumnError,
    format_cli_error,
)
from src.common.io import load_csv, save_dataframe
from src.common.validation import require_columns, require_non_empty


def test_load_csv_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputNotFoundError) as exc_info:
        load_csv(tmp_path / "does_not_exist.csv")
    assert exc_info.value.exit_code == 3
    assert "[InputNotFoundError code=3]" in format_cli_error(exc_info.value)


def test_save_and_load_dataframe(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3.5, 4.5]})
    out = save_dataframe(df, tmp_path / "sub" / "sample.csv")
    loaded = load_csv(out)
    assert loaded.shape == (2, 2)
    assert list(loaded.columns) == ["a", "b"]


def test_validation_guards() -> None:
    empty_df = pd.DataFrame()
    with pytest.raises(EmptyDataError):
        require_non_empty(empty_df)

    df = pd.DataFrame({"BALANCE": [100.0]})
    with pytest.raises(MissingColumnError):
        require_columns(df, ["BALANCE", "PURCHASES"], context="test")
