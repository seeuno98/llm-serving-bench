"""KV-cache on/off comparison experiment.

Runs the same model+prompt combinations with use_cache=True and
use_cache=False, saves a CSV, and generates a latency plot.

Usage
-----
python -m src.experiments.kv_cache \\
    --model-config configs/model_configs.yaml \\
    --model-key tinyllama \\
    --prompt-config configs/prompts.yaml \\
    --output data/results/kv_cache.csv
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
    model_config: str = typer.Option(
        "configs/model_configs.yaml", "--model-config"
    ),
    model_key: str = typer.Option("tinyllama", "--model-key", "-k"),
    prompt_config: str = typer.Option(
        "configs/prompts.yaml", "--prompt-config"
    ),
    max_new_tokens: int = typer.Option(128, "--max-new-tokens"),
    output: str = typer.Option(
        "data/results/kv_cache.csv", "--output", "-o"
    ),
    plot: bool = typer.Option(True, "--plot/--no-plot"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Compare KV-cache enabled vs disabled across prompt length buckets."""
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

        for use_cache in (True, False):
            typer.echo(
                f"  bucket={bucket}  use_cache={use_cache} ...",
                nl=False,
            )
            result = runner.run(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                batch_size=1,
                seed=seed,
            )
            results.append(result)
            status = f"{result.latency_ms:.0f} ms" if result.success else "FAILED"
            typer.echo(f"  {status}")

    out_path = save_results(results, root / output)
    typer.echo(f"\nResults saved to: {out_path}")

    if plot:
        _make_plot(results, root / "data/results/plots/kv_cache_latency.png")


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

    fig, ax = plt.subplots(figsize=(8, 5))
    for cache_val, grp in df.groupby("use_cache"):
        label = "use_cache=True" if cache_val else "use_cache=False"
        ax.plot(grp["prompt_length"], grp["latency_ms"], marker="o", label=label)

    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("KV-cache: latency vs prompt length")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    typer.echo(f"Plot saved to: {out_path}")


if __name__ == "__main__":
    app()
