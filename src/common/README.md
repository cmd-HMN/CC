# Common Utilities (`src.common`)

[Root](../../README.md) · [Data](../data/README.md) · [Preprocess](../preprocess/README.md) · [Clustering](../clustering/README.md) · **Common**

Shared infrastructure used across all pipeline modules:

| File | Purpose |
| --- | --- |
| [`errors.py`](errors.py) | Typed `PipelineError` hierarchy with deterministic CLI exit codes (`0`, `2`–`9`, `99`) and `format_cli_error`. |
| [`io.py`](io.py) | Safe CSV loading/saving, directory creation, text report writing, and compressed `joblib` persistence. |
| [`plotting.py`](plotting.py) | Headless `Agg` Matplotlib helpers (`PlotSpec`, `PlotArtifact`, `finish_plot`, `draw_heatmap`, `run_plot_jobs`). |
| [`validation.py`](validation.py) | Schema and non-empty DataFrame guards (`require_non_empty`, `require_columns`, `to_float`). |
