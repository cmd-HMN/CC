from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console

_MODULES: dict[str, str] = {
    "data": "src.data.cli",
    "preprocess": "src.preprocess.cli",
    "clustering": "src.clustering.cli",
}

_HELP_TEXT = """Usage: cc-segment <module> [command] [options]

Modules:
  data        Download Kaggle Credit Card dataset, clean missing values, generate EDA charts & report
              Commands: download, run
  preprocess  Scale all behavioral features using StandardScaler and save scaler artifact
              Commands: run
  clustering  Run K-Means (k=2..10), Hierarchical clustering, dendrogram, crosstab & business reports
              Commands: run

Examples:
  cc-segment data download
  cc-segment data run
  cc-segment preprocess run
  cc-segment clustering run"""


def _ensure_repo_root_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    if (Path(repo_root) / "src").is_dir() and repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_repo_root_on_path()
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        Console(markup=False).print(_HELP_TEXT)
        return 0
    module_key, rest = args[0], args[1:]
    target = _MODULES.get(module_key)
    if target is None:
        choices = ", ".join(sorted(_MODULES))
        Console(stderr=True).print(
            f"[bold red][InvalidArgumentError code=2] Unknown module '{module_key}'. Available: {choices}[/bold red]"
        )
        return 2
    mod = importlib.import_module(target)
    return int(mod.main(rest))
