from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.common.errors import EXIT_SUCCESS, EXIT_UNEXPECTED, PipelineError, format_cli_error
from src.common.io import load_csv, save_dataframe, save_model_artifact
from src.preprocess.report import write_preprocess_readme
from src.preprocess.scaling import scale_features

DEFAULT_INPUT_PATH = Path("data/cleaned/cc_cleaned.csv")
DEFAULT_SCALED_PATH = Path("data/processed/scaled_features.csv")
DEFAULT_SCALER_PATH = Path("models/scaler.joblib")
DEFAULT_README_PATH = Path("src/preprocess/README.md")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cc-segment preprocess",
        description="Scale cleaned credit card behavioral features with StandardScaler.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Fit StandardScaler, save scaled CSV, scaler artifact, and README.")
    run.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    run.add_argument("--output", type=Path, default=DEFAULT_SCALED_PATH)
    run.add_argument("--scaler-path", type=Path, default=DEFAULT_SCALER_PATH)
    run.add_argument("--readme-path", type=Path, default=DEFAULT_README_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    console = Console()
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "run":
            cleaned_df = load_csv(args.input)
            scaled_df, scaler, summary = scale_features(cleaned_df)
            save_dataframe(scaled_df, args.output)
            save_model_artifact(scaler, args.scaler_path)
            write_preprocess_readme(summary, args.readme_path)

            table = Table(title="Feature Scaling Summary (StandardScaler)")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")
            table.add_row("Rows × Features", f"{summary.n_rows:,} × {summary.n_features}")
            table.add_row("Max |Scaled Mean|", f"{summary.max_abs_scaled_mean:.2e}")
            table.add_row("Max |Scaled Std - 1|", f"{summary.max_abs_scaled_std_error:.2e}")
            table.add_row("Scaled CSV", str(args.output))
            table.add_row("Scaler Artifact", str(args.scaler_path))
            table.add_row("Preprocess Docs", str(args.readme_path))
            console.print(table)
            return EXIT_SUCCESS

    except PipelineError as exc:
        Console(stderr=True).print(f"[bold red]{format_cli_error(exc)}[/bold red]")
        return exc.exit_code
    except Exception as exc:  # noqa: BLE001
        Console(stderr=True).print(f"[bold red][UnexpectedError code={EXIT_UNEXPECTED}] {exc}[/bold red]")
        return EXIT_UNEXPECTED

    return EXIT_SUCCESS
