"""KV-cache on/off comparison experiment.

Runs the same model + prompt combinations with use_cache=True and
use_cache=False.  For each configuration, executes warmup runs (discarded)
followed by repeated measured runs, then saves a raw CSV plus an aggregated
summary CSV and generates a latency plot from the summary.

Usage
-----
python -m src.experiments.kv_cache \\
    --model-config configs/model_configs.yaml \\
    --model-key tinyllama \\
    --prompt-config configs/prompts.yaml \\
    --warmup-runs 2 \\
    --runs 5 \\
    --output data/results/kv_cache.csv
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.benchmarks.executor import run_with_warmup
from src.benchmarks.prompts import load_prompts_from_yaml
from src.common.logging import save_results, save_summary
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
    warmup_runs: int = typer.Option(
        2, "--warmup-runs", help="Warmup iterations to discard before measuring"
    ),
    runs: int = typer.Option(
        5, "--runs", help="Number of measured iterations per config"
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

    all_results: list[BenchmarkResult] = []

    for bucket in ("short", "medium", "long"):
        try:
            prompts = load_prompts_from_yaml(root / prompt_config, bucket=bucket)
            prompt = prompts[0]
        except Exception:
            prompt = "Describe artificial intelligence."

        for use_cache in (True, False):
            label = f"bucket={bucket}  use_cache={use_cache}"
            run_fn = lambda uc=use_cache, p=prompt: runner.run(  # noqa: E731
                prompt=p,
                max_new_tokens=max_new_tokens,
                use_cache=uc,
                batch_size=1,
                seed=seed,
            )
            results = run_with_warmup(
                run_fn, warmup_runs=warmup_runs, measured_runs=runs, label=label
            )
            all_results.extend(results)

    raw_path = save_results(all_results, root / output)
    summary_out = save_summary(all_results, raw_path)
    typer.echo(f"\nRaw results : {raw_path}")
    typer.echo(f"Summary     : {summary_out}")

    if plot:
        import pandas as pd
        try:
            summary_df = pd.read_csv(summary_out)
        except Exception:
            summary_df = None
        plot_path = root / "data/results/plots/kv_cache_latency.png"
        _make_plot(summary_df, plot_path)


def _make_plot(summary_df, out_path: Path) -> None:  # type: ignore[type-arg]
    """Plot mean latency vs prompt length from the summary CSV."""
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        typer.echo("matplotlib/pandas not available — skipping plot")
        return

    from src.common.utils import ensure_dir

    ensure_dir(out_path.parent)

    if summary_df is None or summary_df.empty:
        typer.echo("Summary is empty — skipping plot")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for cache_val, grp in summary_df.groupby("use_cache"):
        grp = grp.sort_values("prompt_length")
        label = "use_cache=True" if cache_val else "use_cache=False"
        ax.plot(grp["prompt_length"], grp["latency_ms_mean"], marker="o", label=label)
        # Light shaded band between min and max across repeated runs.
        ax.fill_between(
            grp["prompt_length"],
            grp["latency_ms_min"],
            grp["latency_ms_max"],
            alpha=0.15,
        )

    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title("KV-cache: mean latency vs prompt length")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    typer.echo(f"Plot saved to: {out_path}")


if __name__ == "__main__":
    app()
