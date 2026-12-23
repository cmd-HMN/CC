from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.common.io import ensure_directory


@dataclass(frozen=True)
class PlotSpec:
    plot_id: str
    filename: str
    title: str
    caption: str


@dataclass(frozen=True)
class PlotArtifact:
    plot_id: str
    title: str
    caption: str
    path: Path | None
    generated: bool
    skip_reason: str = ""


def skip_plot(spec: PlotSpec, reason: str) -> PlotArtifact:
    return PlotArtifact(
        plot_id=spec.plot_id,
        title=spec.title,
        caption=spec.caption,
        path=None,
        generated=False,
        skip_reason=reason,
    )


def finish_plot(spec: PlotSpec, fig: Figure, output_dir: Path) -> PlotArtifact:
    out_path = output_dir / spec.filename
    ensure_directory(out_path.parent)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return PlotArtifact(
        plot_id=spec.plot_id,
        title=spec.title,
        caption=spec.caption,
        path=out_path,
        generated=True,
    )


def draw_heatmap(
    ax: Axes,
    matrix: np.ndarray,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    title: str,
    cmap: str = "coolwarm",
    vmin: float | None = None,
    vmax: float | None = None,
    annot: bool = True,
    fmt: str = ".2f",
) -> Any:
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    if annot:
        for i, j in np.argwhere(np.isfinite(matrix)):
            val = float(matrix[i, j])
            ax.text(
                int(j),
                int(i),
                format(val, fmt),
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )
    return im


def run_plot_jobs(
    jobs: Sequence[tuple[PlotSpec, Callable[[], PlotArtifact]]],
    progress_callback: Callable[[str], None] | None = None,
) -> list[PlotArtifact]:
    artifacts: list[PlotArtifact] = []
    for spec, job in jobs:
        try:
            artifacts.append(job())
        except Exception as exc:  # noqa: BLE001
            artifacts.append(skip_plot(spec, f"plot failed: {exc}"))
        if progress_callback is not None:
            progress_callback(spec.title)
    return artifacts
