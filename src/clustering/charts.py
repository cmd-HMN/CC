from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA

from src.clustering.hierarchical import HierarchicalResult
from src.clustering.kmeans import KMeansEvaluation, KMeansFitResult
from src.common.plotting import PlotArtifact, PlotSpec, draw_heatmap, finish_plot, run_plot_jobs


def _plot_elbow_curve(eval_res: KMeansEvaluation, output_dir: Path, spec: PlotSpec) -> PlotArtifact:
    ks = [m.k for m in eval_res.metrics]
    inertias = [m.inertia for m in eval_res.metrics]
    sel_inertia = next(m.inertia for m in eval_res.metrics if m.k == eval_res.selected_k)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ks, inertias, marker="o", linewidth=2.2, markersize=7, color="#2563eb", label="Inertia (WCSS)")
    ax.axvline(
        eval_res.selected_k,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Selected Optimal k = {eval_res.selected_k} (Inertia = {sel_inertia:,.0f})",
    )
    ax.scatter([eval_res.selected_k], [sel_inertia], color="#dc2626", s=110, zorder=5)
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Within-Cluster Sum of Squares (Inertia)", fontsize=11)
    ax.set_title("K-Means Elbow Curve (k = 2 to 10)", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    return finish_plot(spec, fig, output_dir)


def _plot_silhouette_scores(eval_res: KMeansEvaluation, output_dir: Path, spec: PlotSpec) -> PlotArtifact:
    ks = [m.k for m in eval_res.metrics]
    sils = [m.silhouette for m in eval_res.metrics]
    sel_sil = next(m.silhouette for m in eval_res.metrics if m.k == eval_res.selected_k)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ks, sils, marker="s", linewidth=2.2, markersize=7, color="#059669", label="Silhouette Score")
    ax.axvline(
        eval_res.selected_k,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Selected k = {eval_res.selected_k} (Silhouette = {sel_sil:.4f})",
    )
    if eval_res.best_silhouette_k != eval_res.selected_k:
        ax.axvline(
            eval_res.best_silhouette_k,
            color="#d97706",
            linestyle=":",
            linewidth=1.8,
            label=f"Max Silhouette k = {eval_res.best_silhouette_k} ({eval_res.best_silhouette_score:.4f})",
        )
    for k, s in zip(ks, sils, strict=True):
        ax.annotate(f"{s:.3f}", (k, s), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Mean Silhouette Score", fontsize=11)
    ax.set_title("K-Means Silhouette Score vs. Number of Clusters (k = 2 to 10)", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    return finish_plot(spec, fig, output_dir)


def _plot_cluster_profile_heatmap(km_res: KMeansFitResult, output_dir: Path, spec: PlotSpec) -> PlotArtifact:
    scaled_prof = km_res.profile_scaled_means
    y_labels = [f"Cluster {p.cluster_id}: {p.name} (n={p.count:,})" for p in km_res.personas]
    x_labels = list(scaled_prof.columns)
    mat = scaled_prof.to_numpy(dtype=float)
    vmax = float(np.max(np.abs(mat)))
    vmax = max(vmax, 1.5)

    fig, ax = plt.subplots(figsize=(15, max(4.5, 1.15 * len(y_labels))))
    im = draw_heatmap(
        ax=ax,
        matrix=mat,
        x_labels=x_labels,
        y_labels=y_labels,
        title=f"K-Means Cluster Feature Profiles (Standardized Mean Z-Scores, k = {km_res.k})",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        annot=True,
        fmt=".2f",
    )
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Mean Z-Score (SD from Overall Mean)")
    fig.tight_layout()
    return finish_plot(spec, fig, output_dir)


def _plot_dendrogram(hier_res: HierarchicalResult, output_dir: Path, spec: PlotSpec) -> PlotArtifact:
    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(
        hier_res.linkage_matrix,
        ax=ax,
        color_threshold=hier_res.dendrogram_cut_threshold,
        no_labels=True,
        above_threshold_color="#6b7280",
    )
    ax.axhline(
        y=hier_res.dendrogram_cut_threshold,
        color="#dc2626",
        linestyle="--",
        linewidth=2.0,
        label=f"Optimal Cut Threshold (k = {hier_res.n_clusters}, Ward distance = {hier_res.dendrogram_cut_threshold:.1f})",
    )
    ax.set_xlabel(f"Sampled Customers (n = {hier_res.sample_size}, random_state = 42)", fontsize=11)
    ax.set_ylabel("Ward Linkage Distance", fontsize=11)
    ax.set_title(
        f"Agglomerative Hierarchical Clustering Dendrogram (Ward Linkage, n = {hier_res.sample_size})",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="upper right", frameon=True, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return finish_plot(spec, fig, output_dir)


def _plot_crosstab_heatmap(hier_res: HierarchicalResult, output_dir: Path, spec: PlotSpec) -> PlotArtifact:
    ct = hier_res.crosstab
    mat = ct.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = draw_heatmap(
        ax=ax,
        matrix=mat,
        x_labels=[f"Hier {c}" for c in ct.columns],
        y_labels=[f"K-Means {r}" for r in ct.index],
        title=(
            f"K-Means vs. Hierarchical Cluster Cross-Tabulation\n"
            f"(Aligned Agreement: {hier_res.aligned_agreement_pct:.1f}% | ARI: {hier_res.adjusted_rand_index:.3f} | NMI: {hier_res.normalized_mutual_info:.3f})"
        ),
        cmap="YlGnBu",
        vmin=0.0,
        vmax=float(mat.max()),
        annot=True,
        fmt=".0f",
    )
    ax.set_xlabel("Agglomerative Clustering Assignment", fontsize=11)
    ax.set_ylabel("K-Means Cluster Assignment", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Customer Count")
    fig.tight_layout()
    return finish_plot(spec, fig, output_dir)


def _plot_pca_projection(
    scaled_df: pd.DataFrame,
    km_res: KMeansFitResult,
    hier_res: HierarchicalResult,
    output_dir: Path,
    spec: PlotSpec,
) -> PlotArtifact:
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled_df.to_numpy(dtype=float))
    var_pct = 100.0 * pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    cmap = plt.get_cmap("tab10")

    for ax, labels, title in [
        (axes[0], km_res.labels, f"K-Means (k={km_res.k}, Silhouette={km_res.silhouette:.3f})"),
        (axes[1], hier_res.labels, f"Hierarchical Ward (k={hier_res.n_clusters}, Silhouette={hier_res.silhouette:.3f})"),
    ]:
        for cid in sorted(np.unique(labels)):
            mask = labels == cid
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=10,
                alpha=0.55,
                color=cmap(int(cid) % 10),
                label=f"Cluster {cid} (n={int(mask.sum()):,})",
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(f"PC1 ({var_pct[0]:.1f}% variance)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(markerscale=2, fontsize=8, frameon=True)
    axes[0].set_ylabel(f"PC2 ({var_pct[1]:.1f}% variance)")
    fig.suptitle("2D PCA Projection: K-Means vs. Agglomerative Hierarchical Clusters", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return finish_plot(spec, fig, output_dir)


def generate_clustering_plots(
    scaled_df: pd.DataFrame,
    eval_res: KMeansEvaluation,
    km_res: KMeansFitResult,
    hier_res: HierarchicalResult,
    assets_dir: Path,
) -> list[PlotArtifact]:
    specs = [
        PlotSpec(
            plot_id="elbow_curve",
            filename="elbow_curve.png",
            title="K-Means Elbow Curve",
            caption="Within-cluster sum of squares (inertia) across k=2..10 highlighting the optimal elbow point.",
        ),
        PlotSpec(
            plot_id="silhouette_scores",
            filename="silhouette_scores.png",
            title="K-Means Silhouette Scores",
            caption="Mean Silhouette Score across k=2..10 to cross-validate cluster separation against the Elbow Method.",
        ),
        PlotSpec(
            plot_id="cluster_profile_heatmap",
            filename="cluster_profile_heatmap.png",
            title="Cluster Feature Profile Heatmap",
            caption="Standardized feature means (z-scores) across all 17 behavioral variables per K-Means customer segment.",
        ),
        PlotSpec(
            plot_id="hierarchical_dendrogram",
            filename="hierarchical_dendrogram.png",
            title="Hierarchical Clustering Dendrogram (300-Row Sample)",
            caption="Ward-linkage dendrogram on a 300-customer random sample with horizontal threshold cut for optimal k.",
        ),
        PlotSpec(
            plot_id="kmeans_vs_hierarchical_crosstab",
            filename="kmeans_vs_hierarchical_crosstab.png",
            title="K-Means vs. Hierarchical Cross-Tabulation",
            caption="Customer assignment overlap (pd.crosstab) between K-Means and scikit-learn AgglomerativeClustering.",
        ),
        PlotSpec(
            plot_id="pca_cluster_projection",
            filename="pca_cluster_projection.png",
            title="2D PCA Cluster Projection",
            caption="Side-by-side 2D PCA projection comparing K-Means and Ward Agglomerative cluster geometry.",
        ),
    ]
    jobs = [
        (specs[0], lambda: _plot_elbow_curve(eval_res, assets_dir, specs[0])),
        (specs[1], lambda: _plot_silhouette_scores(eval_res, assets_dir, specs[1])),
        (specs[2], lambda: _plot_cluster_profile_heatmap(km_res, assets_dir, specs[2])),
        (specs[3], lambda: _plot_dendrogram(hier_res, assets_dir, specs[3])),
        (specs[4], lambda: _plot_crosstab_heatmap(hier_res, assets_dir, specs[4])),
        (specs[5], lambda: _plot_pca_projection(scaled_df, km_res, hier_res, assets_dir, specs[5])),
    ]
    return run_plot_jobs(jobs)
