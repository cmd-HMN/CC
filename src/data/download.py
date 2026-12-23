from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

from src.common.errors import InputNotFoundError, ReportWriteError
from src.common.io import ensure_directory

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/arjunbhasin2013/ccdata"
DEFAULT_RAW_FILENAME = "CC GENERAL.csv"


def download_dataset(
    output_dir: Path,
    url: str = DATASET_URL,
    force: bool = False,
) -> Path:
    ensure_directory(output_dir)
    csv_path = output_dir / DEFAULT_RAW_FILENAME
    if csv_path.exists() and not force:
        return csv_path

    zip_path = output_dir / "ccdata.zip"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "credit-segmentation/0.1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, zip_path.open("wb") as f:
            f.write(resp.read())
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(output_dir)
    except Exception as exc:
        raise ReportWriteError(f"Failed to download or extract dataset from '{url}': {exc}") from exc
    finally:
        if zip_path.exists():
            zip_path.unlink(missing_ok=True)

    if not csv_path.exists():
        raise InputNotFoundError(
            f"Expected '{DEFAULT_RAW_FILENAME}' after extracting archive into '{output_dir}'."
        )
    return csv_path
