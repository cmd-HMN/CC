from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.clustering.charts import generate_clustering_plots
from src.clustering.hierarchical import run_hierarchical_clustering
from src.clustering.kmeans import evaluate_kmeans_range, fit_final_kmeans
from src.clustering.report import write_clustering_readme, write_comparison_report
from src.common.errors import EXIT_SUCCESS, EXIT_UNEXPECTED, PipelineError, format_cli_error
from src.common.io import load_csv, save_dataframe, save_model_artifact

DEFAULT_CLEANED_PATH = Path("data/cleaned/cc_cleaned.csv")
DEFAULT_SCALED_PATH = Path("data/processed/scaled_features.csv")
DEFAULT_CLUSTERED_PATH = Path("data/processed/clustered_customers.csv")
DEFAULT_MODEL_PATH = Path("models/kmeans_model.joblib")
DEFAULT_ASSETS_DIR = Path("src/assets")
DEFAULT_README_PATH = Path("src/clustering/README.md")
DEFAULT_REPORT_PATH = Path("reports/clustering_comparison_report.md")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cc-segment clustering",
        description="Run K-Means (k=2..10), Hierarchical clustering, charts, and comparison reports.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Execute Part 1 (K-Means) and Part 2 (Hierarchical) clustering pipeline.")
    run.add_argument("--cleaned", type=Path, default=DEFAULT_CLEANED_PATH)
    run.add_argument("--scaled", type=Path, default=DEFAULT_SCALED_PATH)
    run.add_argument("--clustered-output", type=Path, default=DEFAULT_CLUSTERED_PATH)
    run.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    run.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    run.add_argument("--readme-path", type=Path, default=DEFAULT_README_PATH)
    run.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    run.add_argument("--k-min", type=int, default=2)
    run.add_argument("--k-max", type=int, default=10)
    run.add_argument("--optimal-k", type=int, default=None, help="Optional override for selected k.")
    run.add_argument("--sample-size", type=int, default=300, help="Sample size for scipy dendrogram.")
    run.add_argument("--random-state", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    console = Console()
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "run":
            cleaned_df = load_csv(args.cleaned)
            scaled_df = load_csv(args.scaled)

            eval_res = evaluate_kmeans_range(
                scaled_df,
                k_min=args.k_min,
                k_max=args.k_max,
                random_state=args.random_state,
                selected_k_override=args.optimal_k,
            )
            km_res = fit_final_kmeans(
                scaled_df,
                cleaned_df,
                k=eval_res.selected_k,
                random_state=args.random_state,
            )
            hier_res = run_hierarchical_clustering(
                scaled_df,
                cleaned_df,
                kmeans_labels=km_res.labels,
                n_clusters=eval_res.selected_k,
                sample_size=args.sample_size,
                random_state=args.random_state,
            )

            clustered_df = cleaned_df.copy()
            clustered_df["KMeans_Cluster"] = km_res.labels
            clustered_df["Hierarchical_Cluster"] = hier_res.labels
            save_dataframe(clustered_df, args.clustered_output)
            save_model_artifact(km_res.model, args.model_path)

            metrics_df = pd.DataFrame(
                [
                    {
                        "k": m.k,
                        "inertia": m.inertia,
                        "silhouette": m.silhouette,
                        "fit_time_s": m.fit_time_s,
                    }
                    for m in eval_res.metrics
                ]
            )
            save_dataframe(metrics_df, args.assets_dir / "kmeans_metrics.csv")
            save_dataframe(km_res.profile_raw_means.reset_index(), args.assets_dir / "cluster_profiles_raw.csv")
            save_dataframe(hier_res.crosstab.reset_index(), args.assets_dir / "kmeans_vs_hierarchical_crosstab.csv")

            artifacts = generate_clustering_plots(scaled_df, eval_res, km_res, hier_res, args.assets_dir)
            write_clustering_readme(eval_res, km_res, hier_res, artifacts, args.readme_path)
            write_comparison_report(eval_res, km_res, hier_res, args.report_path)

            table = Table(title=f"Clustering Pipeline Summary (Selected k = {eval_res.selected_k})")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")
            table.add_row("Elbow k / Best Silhouette k", f"{eval_res.elbow_k} / {eval_res.best_silhouette_k} ({eval_res.best_silhouette_score:.4f})")
            table.add_row("K-Means Inertia / Silhouette", f"{km_res.inertia:,.2f} / {km_res.silhouette:.4f}")
            table.add_row("Hierarchical Silhouette", f"{hier_res.silhouette:.4f}")
            table.add_row("Dendrogram Cut Threshold", f"{hier_res.dendrogram_cut_threshold:.2f} (n={hier_res.sample_size})")
            table.add_row("Aligned Agreement / ARI / NMI", f"{hier_res.aligned_agreement_pct:.1f}% / {hier_res.adjusted_rand_index:.4f} / {hier_res.normalized_mutual_info:.4f}")
            table.add_row("Model Artifact", str(args.model_path))
            table.add_row("Comparison Report", str(args.report_path))
            console.print(table)
            return EXIT_SUCCESS

    except PipelineError as exc:
        Console(stderr=True).print(f"[bold red]{format_cli_error(exc)}[/bold red]")
        return exc.exit_code
    except Exception as exc:  # noqa: BLE001
        Console(stderr=True).print(f"[bold red][UnexpectedError code={EXIT_UNEXPECTED}] {exc}[/bold red]")
        return EXIT_UNEXPECTED

    return EXIT_SUCCESS
