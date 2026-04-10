"""Quantization comparison experiment.

Compares float16 (baseline), INT8, and INT4 across latency, throughput,
and peak memory.

Usage
-----
python -m src.experiments.quantization \\
    --model-config configs/model_configs.yaml \\
    --model-key tinyllama \\
    --output data/results/quantization.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import typer

from src.benchmarks.prompts import load_prompts_from_yaml
from src.common.logging import save_results
from src.common.metrics import BenchmarkResult
from src.common.utils import load_model_config, repo_root

app = typer.Typer(add_completion=False)


class _RunConfig(NamedTuple):
    runner_type: str
    quantization: str


_CONFIGS: list[_RunConfig] = [
    _RunConfig("hf", "none"),
    _RunConfig("hf_quantized", "int8"),
    _RunConfig("hf_quantized", "int4"),
]


@app.command()
def main(
    model_config: str = typer.Option("configs/model_configs.yaml", "--model-config"),
    model_key: str = typer.Option("tinyllama", "--model-key", "-k"),
    prompt_config: str = typer.Option("configs/prompts.yaml", "--prompt-config"),
    max_new_tokens: int = typer.Option(128, "--max-new-tokens"),
    output: str = typer.Option("data/results/quantization.csv", "--output", "-o"),
    plot: bool = typer.Option(True, "--plot/--no-plot"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Compare none / int8 / int4 quantization on latency, throughput, and memory."""
    root = repo_root()
    cfg = load_model_config(root / model_config, model_key)
    model_name: str = cfg["model_name"]
    dtype: str = cfg.get("dtype", "float16")

    try:
        prompts = load_prompts_from_yaml(root / prompt_config, bucket="medium")
        prompt = prompts[0]
    except Exception:
        prompt = "Describe artificial intelligence in detail."

    results: list[BenchmarkResult] = []

    for run_cfg in _CONFIGS:
        typer.echo(
            f"  runner={run_cfg.runner_type}  quant={run_cfg.quantization} ...",
            nl=False,
        )
        try:
            runner = _build_runner(run_cfg, model_name, dtype)
            result = runner.run(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                batch_size=1,
                seed=seed,
            )
        except Exception as exc:  # noqa: BLE001
            result = BenchmarkResult(
                runner_type=run_cfg.runner_type,
                model_name=model_name,
                quantization=run_cfg.quantization,
                success=False,
                error_message=str(exc),
            )

        results.append(result)
        status = (
            f"{result.latency_ms:.0f} ms  {result.peak_memory_mb:.0f} MB"
            if result.success
            else f"FAILED: {result.error_message}"
        )
        typer.echo(f"  {status}")

    out_path = save_results(results, root / output)
    typer.echo(f"\nResults saved to: {out_path}")

    if plot:
        _make_plot(results, root / "data/results/plots/quantization.png")


def _build_runner(run_cfg: _RunConfig, model_name: str, dtype: str):
    if run_cfg.runner_type == "hf":
        from src.models.hf_runner import HFRunner
        return HFRunner(model_name=model_name, dtype=dtype)
    from src.models.hf_quantized_runner import HFQuantizedRunner
    return HFQuantizedRunner(
        model_name=model_name,
        quantization=run_cfg.quantization,
        dtype=dtype,
    )


def _make_plot(results: list[BenchmarkResult], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        typer.echo("matplotlib/pandas not available — skipping plot")
        return

    from src.common.utils import ensure_dir

    ensure_dir(out_path.parent)
    df = pd.DataFrame([r.to_dict() for r in results if r.success])
    if df.empty:
        return

    labels = df["quantization"].tolist()
    x = range(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].bar(x, df["latency_ms"])
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Latency (ms)"); axes[0].set_title("Latency")

    axes[1].bar(x, df["tokens_per_sec"])
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Tokens / sec"); axes[1].set_title("Throughput")

    axes[2].bar(x, df["peak_memory_mb"])
    axes[2].set_xticks(list(x)); axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Peak memory (MB)"); axes[2].set_title("Peak memory")

    fig.suptitle("Quantization comparison", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    typer.echo(f"Plot saved to: {out_path}")


if __name__ == "__main__":
    app()
