"""Long-context / prompt-length scaling experiment.

Sweeps prompt length from a short baseline up to the model's maximum context
and plots how latency and TTFT scale.

Usage
-----
python -m src.experiments.long_context \\
    --model-config configs/model_configs.yaml \\
    --model-key tinyllama \\
    --output data/results/long_context.csv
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
    max_new_tokens: int = typer.Option(64, "--max-new-tokens"),
    output: str = typer.Option("data/results/long_context.csv", "--output", "-o"),
    plot: bool = typer.Option(True, "--plot/--no-plot"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Measure latency and TTFT across short / medium / long prompts."""
    root = repo_root()
    cfg = load_model_config(root / model_config, model_key)
    model_name: str = cfg["model_name"]
    dtype: str = cfg.get("dtype", "float16")

    typer.echo(f"Loading model: {model_name}")
    runner = HFRunner(model_name=model_name, dtype=dtype)

    results: list[BenchmarkResult] = []

    for bucket in ("short", "medium", "long"):
        try:
            prompts = load_prompts_from_yaml(root / prompt_config, bucket=bucket)
            prompt = prompts[0]
        except Exception:
            prompt = "Describe artificial intelligence."

        typer.echo(f"  bucket={bucket} ...", nl=False)
        result = runner.run(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            batch_size=1,
            seed=seed,
        )
        results.append(result)
        status = (
            f"prompt_len={result.prompt_length}  "
            f"ttft={result.ttft_ms:.0f} ms  "
            f"latency={result.latency_ms:.0f} ms"
            if result.success
            else f"FAILED"
        )
        typer.echo(f"  {status}")

    out_path = save_results(results, root / output)
    typer.echo(f"\nResults saved to: {out_path}")

    if plot:
        _make_plot(results, root / "data/results/plots/long_context.png")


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

    df = df.sort_values("prompt_length")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(df["prompt_length"], df["ttft_ms"], marker="o", color="tab:orange")
    axes[0].set_xlabel("Prompt length (tokens)")
    axes[0].set_ylabel("TTFT (ms)")
    axes[0].set_title("Time to first token vs prompt length")

    axes[1].plot(df["prompt_length"], df["latency_ms"], marker="s", color="tab:blue")
    axes[1].set_xlabel("Prompt length (tokens)")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_title("End-to-end latency vs prompt length")

    fig.suptitle("Long-context scaling", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    typer.echo(f"Plot saved to: {out_path}")


if __name__ == "__main__":
    app()
