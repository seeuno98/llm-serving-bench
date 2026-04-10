"""Batch-size sweep experiment.

Measures how throughput and latency scale as batch size increases.

Usage
-----
python -m src.experiments.batching \\
    --model-config configs/model_configs.yaml \\
    --model-key tinyllama \\
    --batch-sizes 1,2,4,8 \\
    --output data/results/batching.csv
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.benchmarks.prompts import load_prompts_from_yaml
from src.common.logging import save_results
from src.common.metrics import BenchmarkResult
from src.common.utils import load_model_config, repo_root
from src.models.hf_runner import HFRunner

app = typer.Typer(add_completion=False)


@app.command()
def main(
    model_config: str = typer.Option("configs/model_configs.yaml", "--model-config"),
    model_key: str = typer.Option("tinyllama", "--model-key", "-k"),
    prompt_config: str = typer.Option("configs/prompts.yaml", "--prompt-config"),
    batch_sizes: str = typer.Option("1,2,4,8", "--batch-sizes"),
    max_new_tokens: int = typer.Option(128, "--max-new-tokens"),
    output: str = typer.Option("data/results/batching.csv", "--output", "-o"),
    plot: bool = typer.Option(True, "--plot/--no-plot"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Sweep batch sizes and measure throughput / latency."""
    root = repo_root()
    cfg = load_model_config(root / model_config, model_key)
    model_name: str = cfg["model_name"]
    dtype: str = cfg.get("dtype", "float16")

    sizes = [int(s.strip()) for s in batch_sizes.split(",")]

    # Use the medium-length prompt as a representative workload
    try:
        prompts = load_prompts_from_yaml(root / prompt_config, bucket="medium")
        prompt = prompts[0]
    except Exception:
        prompt = "Describe artificial intelligence in detail."

    typer.echo(f"Loading model: {model_name}")
    runner = HFRunner(model_name=model_name, dtype=dtype)

    results: list[BenchmarkResult] = []

    for bs in sizes:
        typer.echo(f"  batch_size={bs} ...", nl=False)
        result = runner.run(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            batch_size=bs,
            seed=seed,
        )
        results.append(result)
        status = f"{result.tokens_per_sec:.1f} tok/s  {result.latency_ms:.0f} ms" if result.success else "FAILED"
        typer.echo(f"  {status}")

    out_path = save_results(results, root / output)
    typer.echo(f"\nResults saved to: {out_path}")

    if plot:
        _make_plots(results, root / "data/results/plots")


def _make_plots(results: list[BenchmarkResult], plots_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        typer.echo("matplotlib/pandas not available — skipping plot")
        return

    from src.common.utils import ensure_dir

    ensure_dir(plots_dir)
    df = pd.DataFrame([r.to_dict() for r in results if r.success])
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(df["batch_size"].astype(str), df["latency_ms"])
    axes[0].set_xlabel("Batch size")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("Latency vs batch size")

    axes[1].bar(df["batch_size"].astype(str), df["tokens_per_sec"])
    axes[1].set_xlabel("Batch size")
    axes[1].set_ylabel("Tokens / sec")
    axes[1].set_title("Throughput vs batch size")

    fig.tight_layout()
    out_path = plots_dir / "batching.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    typer.echo(f"Plot saved to: {out_path}")


if __name__ == "__main__":
    app()
