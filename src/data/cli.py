from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.common.errors import EXIT_SUCCESS, EXIT_UNEXPECTED, PipelineError, format_cli_error
from src.common.io import load_csv, save_dataframe
from src.data.analysis import run_eda
from src.data.cleaning import clean_credit_card_data
from src.data.download import DEFAULT_RAW_FILENAME, download_dataset
from src.data.report import generate_eda_plots, write_data_readme

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_CLEANED_PATH = Path("data/cleaned/cc_cleaned.csv")
DEFAULT_ASSETS_DIR = Path("src/assets")
DEFAULT_README_PATH = Path("src/data/README.md")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cc-segment data",
        description="Download, clean, and audit the Credit Card Customer Segmentation dataset.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="Download CC GENERAL.csv from Kaggle.")
    dl.add_argument("--output-dir", type=Path, default=DEFAULT_RAW_DIR)
    dl.add_argument("--force", action="store_true", help="Re-download even if CSV already exists.")

    run = sub.add_parser("run", help="Clean dataset, run EDA, generate charts and src/data/README.md.")
    run.add_argument("--input", type=Path, default=DEFAULT_RAW_DIR / DEFAULT_RAW_FILENAME)
    run.add_argument("--output", type=Path, default=DEFAULT_CLEANED_PATH)
    run.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    run.add_argument("--readme-path", type=Path, default=DEFAULT_README_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    console = Console()
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "download":
            csv_path = download_dataset(args.output_dir, force=args.force)
            console.print(f"[bold green]Dataset ready:[/bold green] {csv_path}")
            return EXIT_SUCCESS

        if args.command == "run":
            raw_df = load_csv(args.input)
            cleaned_df, summary = clean_credit_card_data(raw_df)
            save_dataframe(cleaned_df, args.output)
            eda = run_eda(cleaned_df)
            artifacts = generate_eda_plots(cleaned_df, summary, eda, args.assets_dir)
            write_data_readme(summary, eda, artifacts, args.readme_path)

            table = Table(title="Data Cleaning & Audit Summary")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")
            table.add_row("Raw Shape", f"{summary.raw_rows:,} × {summary.raw_cols}")
            table.add_row("Cleaned Shape", f"{summary.cleaned_rows:,} × {summary.cleaned_cols}")
            table.add_row("Dropped CUST_ID", str(summary.dropped_id_column))
            table.add_row("Missing Imputed", ", ".join(f"{k}: {v}" for k, v in summary.missing_before.items()) or "0")
            table.add_row("Cleaned CSV", str(args.output))
            table.add_row("EDA Report", str(args.readme_path))
            console.print(table)
            return EXIT_SUCCESS

    except PipelineError as exc:
        Console(stderr=True).print(f"[bold red]{format_cli_error(exc)}[/bold red]")
        return exc.exit_code
    except Exception as exc:  # noqa: BLE001
        Console(stderr=True).print(f"[bold red][UnexpectedError code={EXIT_UNEXPECTED}] {exc}[/bold red]")
        return EXIT_UNEXPECTED

    return EXIT_SUCCESS
