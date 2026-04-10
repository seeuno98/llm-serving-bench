"""CLI entry point: sweep over a benchmark_matrix.yaml config and save all results.

Usage
-----
python -m src.benchmarks.run_matrix \\
    --config configs/benchmark_matrix.yaml \\
    --model-config configs/model_configs.yaml \\
    --output data/results/matrix.csv
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import typer

from src.benchmarks.prompts import load_prompts_from_yaml
from src.benchmarks.run_single import _build_and_run
from src.common.logging import save_results
from src.common.metrics import BenchmarkResult
from src.common.utils import load_yaml, repo_root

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
        help="Output CSV path (overrides matrix config)",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print planned runs without executing"
    ),
) -> None:
    """Sweep all combinations defined in benchmark_matrix.yaml."""
    root = repo_root()
    matrix = load_yaml(root / config)
    model_cfgs = load_yaml(root / model_config)

    output_path = output or matrix.get("output_file", "data/results/matrix.csv")
    warmup = matrix.get("warmup_runs", 1)
    timed = matrix.get("timed_runs", 3)
    max_new_tokens = matrix.get("max_new_tokens", 128)
    prompt_buckets: dict[str, int] = matrix.get("prompt_length_buckets", {"short": 64})

    runs = list(
        itertools.product(
            matrix.get("model_keys", []),
            matrix.get("runner_types", ["hf"]),
            matrix.get("quantization_levels", ["none"]),
            matrix.get("use_cache_values", [True]),
            matrix.get("batch_sizes", [1]),
            list(prompt_buckets.keys()),
        )
    )

    total = len(runs) * timed
    typer.echo(f"Planned {len(runs)} configurations × {timed} timed runs = {total} total runs")

    if dry_run:
        for r in runs:
            typer.echo(f"  {r}")
        return

    all_results: list[BenchmarkResult] = []

    for idx, (model_key, runner_type, quant, use_cache, batch_size, bucket) in enumerate(runs, 1):
        cfg = model_cfgs.get(model_key, {})
        model_name: str = cfg.get("model_name", model_key)
        dtype: str = cfg.get("dtype", "float16")

        # Load a representative prompt for this bucket
        try:
            prompts = load_prompts_from_yaml(root / prompt_config, bucket=bucket)
            prompt = prompts[0] if prompts else "Describe machine learning."
        except Exception:
            prompt = "Describe machine learning."

        typer.echo(
            f"[{idx}/{len(runs)}] {model_key} | {runner_type} | {quant} | "
            f"cache={use_cache} | bs={batch_size} | {bucket}"
        )

        # Warm-up (results discarded)
        for _ in range(warmup):
            _build_and_run(
                runner=runner_type,
                model_name=model_name,
                quantization=quant,
                dtype=dtype,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                batch_size=batch_size,
                seed=0,
            )

        # Timed runs
        for run_idx in range(timed):
            result = _build_and_run(
                runner=runner_type,
                model_name=model_name,
                quantization=quant,
                dtype=dtype,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                batch_size=batch_size,
                seed=run_idx,
            )
            all_results.append(result)

        # Flush after each config so partial results are safe
        save_results(all_results[-timed:], root / output_path)

    typer.echo(f"\nAll done. Results saved to: {root / output_path}")


if __name__ == "__main__":
    app()
