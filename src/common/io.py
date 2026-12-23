from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.common.errors import (
    EmptyDataError,
    InputNotFoundError,
    MalformedDataError,
    ReportWriteError,
)


def ensure_directory(path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ReportWriteError(f"Failed to create directory '{path}': {exc}") from exc
    return path


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise InputNotFoundError(f"Input file not found: '{path}'.")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise MalformedDataError(f"Failed to read CSV '{path}': {exc}") from exc
    if df.empty:
        raise EmptyDataError(f"Input CSV '{path}' is empty.")
    return df


def save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    ensure_directory(path.parent)
    try:
        df.to_csv(path, index=False)
    except OSError as exc:
        raise ReportWriteError(f"Failed to write CSV '{path}': {exc}") from exc
    return path


def write_text_file(content: str, path: Path) -> Path:
    ensure_directory(path.parent)
    try:
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise ReportWriteError(f"Failed to write text file '{path}': {exc}") from exc
    return path


def save_model_artifact(model: Any, path: Path, compress: int = 3) -> Path:
    ensure_directory(path.parent)
    try:
        joblib.dump(model, path, compress=compress)
    except Exception as exc:
        raise ReportWriteError(f"Failed to save joblib artifact '{path}': {exc}") from exc
    return path


def load_model_artifact(path: Path) -> Any:
    if not path.exists():
        raise InputNotFoundError(f"Model artifact not found: '{path}'.")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise MalformedDataError(f"Failed to load joblib artifact '{path}': {exc}") from exc
