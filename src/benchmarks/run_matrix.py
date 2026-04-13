"""CLI entry point: sweep over a benchmark_matrix.yaml config and save all results.

When a single model_key is configured, default output is written under
``data/results/matrix/<model_slug>/``.  Pass ``--output`` to override.

``run_matrix`` is independent of ``run_single``: it reads from
``benchmark_matrix.yaml`` and writes its own raw/summary CSVs and plots.
It never reads ``single.csv`` or any ``run_single`` output.

Usage
-----
python -m src.benchmarks.run_matrix \\
    --config configs/benchmark_matrix.yaml \\
    --warmup-runs 2 \\
    --runs 5
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import typer

from src.analysis.plot_results import (
    load_summary_csv,
    default_plot_dir,
    plot_kv_cache_latency,
    plot_throughput_vs_batch,
)
from src.benchmarks.executor import run_with_warmup
from src.benchmarks.prompts import load_prompts_from_yaml
from src.benchmarks.run_single import _build_runner
from src.common.logging import save_results, save_summary
from src.common.metrics import BenchmarkResult
from src.common.utils import load_yaml, model_slug, repo_root

app = typer.Typer(add_completion=False)


@app.command()
def main(
    config: str = typer.Option(
        "configs/benchmark_matrix.yaml",
        "--config",
        "-c",
        help="Path to benchmark_matrix.yaml",
    ),
    model_config: str = typer.Option(
        "configs/model_configs.yaml",
        "--model-config",
        help="Path to model_configs.yaml",
    ),
    prompt_config: str = typer.Option(
        "configs/prompts.yaml",
        "--prompt-config",
        help="Path to prompts.yaml",
    ),
    output: str = typer.Option(
        "",
        "--output",
        "-o",
        help=(
            "Raw CSV output path.  With a single model_key defaults to "
            "data/results/matrix/<model_slug>/matrix.csv"
        ),
    ),
    warmup_runs: int = typer.Option(
        -1,
        "--warmup-runs",
        help="Warmup iterations per config (overrides matrix YAML; default 2)",
    ),
    runs: int = typer.Option(
        -1,
        "--runs",
        help="Measured iterations per config (overrides matrix YAML; default 5)",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print planned configs without executing"
    ),
) -> None:
    """Sweep all combinations defined in benchmark_matrix.yaml; write raw + summary + plots."""
    root = repo_root()
    matrix = load_yaml(root / config)
    model_cfgs = load_yaml(root / model_config)

    # CLI flags take precedence over YAML; fall back to YAML or hardcoded defaults.
    n_warmup = warmup_runs if warmup_runs >= 0 else matrix.get("warmup_runs", 2)
    n_runs = runs if runs >= 0 else matrix.get("timed_runs", 5)
    max_new_tokens = matrix.get("max_new_tokens", 128)
    prompt_buckets: dict[str, int] = matrix.get("prompt_length_buckets", {"short": 64})
    model_keys: list[str] = matrix.get("model_keys", [])

    # Derive output path.
    if output:
        output_path = Path(output)
    elif len(model_keys) == 1:
        first_model_name = model_cfgs.get(model_keys[0], {}).get("model_name", model_keys[0])
        slug = model_slug(first_model_name)
        output_path = root / "data" / "results" / "matrix" / slug / "matrix.csv"
    else:
        # Multiple models: write to a shared path.
        output_path = root / "data" / "results" / "matrix" / "matrix.csv"

    configs = list(
        itertools.product(
            model_keys,
            matrix.get("runner_types", ["hf"]),
            matrix.get("quantization_levels", ["none"]),
            matrix.get("use_cache_values", [True]),
            matrix.get("batch_sizes", [1]),
            list(prompt_buckets.keys()),
        )
    )

    typer.echo(
        f"Planned {len(configs)} config(s) × {n_warmup} warmup + {n_runs} measured "
        f"= {len(configs) * n_runs} total measured runs"
    )
    typer.echo(f"Output      : {output_path}")

    if dry_run:
        for cfg in configs:
            typer.echo(f"  {cfg}")
        return

    all_results: list[BenchmarkResult] = []
    # Cache runners keyed by (runner_type, model_name, quantization, dtype) so
    # the model is loaded once per unique backend, not once per config row.
    runner_cache: dict[tuple, Any] = {}

    for idx, (model_key, runner_type, quant, use_cache, batch_size, bucket) in enumerate(configs, 1):
        cfg = model_cfgs.get(model_key, {})
        model_name: str = cfg.get("model_name", model_key)
        dtype: str = cfg.get("dtype", "float16")

        runner_key = (runner_type, model_name, quant, dtype)
        if runner_key not in runner_cache:
            typer.echo(f"Loading runner: {runner_type}  model={model_name}  quant={quant}")
            runner_cache[runner_key] = _build_runner(runner_type, model_name, quant, dtype)
        runner = runner_cache[runner_key]

        try:
            prompts = load_prompts_from_yaml(root / prompt_config, bucket=bucket)
            prompt = prompts[0] if prompts else "Describe machine learning."
        except Exception:
            prompt = "Describe machine learning."

        label = (
            f"[{idx}/{len(configs)}] {model_key} | {runner_type} | {quant} | "
            f"cache={use_cache} | bs={batch_size} | {bucket}"
        )
        run_fn = lambda: runner.run(  # noqa: E731
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
            batch_size=batch_size,
            seed=42,
        )

        batch_results = run_with_warmup(
            run_fn, warmup_runs=n_warmup, measured_runs=n_runs, label=label
        )
        all_results.extend(batch_results)

        # Flush raw results after each config so partial runs are not lost.
        save_results(batch_results, output_path)

    raw_path = output_path.resolve()
    summary_out = save_summary(all_results, raw_path)
    typer.echo(f"\nRaw results : {raw_path}")
    typer.echo(f"Summary     : {summary_out}")

    # Auto-generate plots from the summary.
    df = load_summary_csv(summary_out)
    if df is not None:
        plot_dir = default_plot_dir(summary_out)
        kv_plot = plot_dir / "kv_cache_latency.png"
        tp_plot = plot_dir / "throughput_vs_batch.png"
        plot_kv_cache_latency(df, kv_plot)
        plot_throughput_vs_batch(df, tp_plot)
        typer.echo(f"Plot        : {kv_plot}")
        typer.echo(f"Plot        : {tp_plot}")


if __name__ == "__main__":
    app()
