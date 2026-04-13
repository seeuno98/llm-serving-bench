"""KV-cache on/off comparison experiment.

Runs the same model + prompt combinations with use_cache=True and
use_cache=False.  For each configuration, executes warmup runs (discarded)
followed by repeated measured runs, then saves a raw CSV plus an aggregated
summary CSV and generates a latency plot from the summary.

Default output is organised under ``data/results/baseline/<model_slug>/``
unless ``--output`` is supplied explicitly.

Usage
-----
python -m src.experiments.kv_cache \\
    --model-key tinyllama \\
    --warmup-runs 2 \\
    --runs 5
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.analysis.plot_results import load_summary_csv, plot_kv_cache_latency
from src.benchmarks.executor import run_with_warmup
from src.benchmarks.prompts import load_prompts_from_yaml
from src.common.logging import save_results, save_summary
from src.common.metrics import BenchmarkResult
from src.common.utils import load_model_config, model_slug, repo_root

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
        "",
        "--output",
        "-o",
        help=(
            "Raw CSV output path.  Defaults to "
            "data/results/baseline/<model_slug>/baseline.csv"
        ),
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

    # Derive default output path from the model slug when not overridden.
    slug = model_slug(model_name)
    raw_csv = Path(output) if output else (
        root / "data" / "results" / "baseline" / slug / "baseline.csv"
    )

    typer.echo(f"Loading model: {model_name}")
    from src.models.hf_runner import HFRunner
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

    raw_path = save_results(all_results, raw_csv)
    summary_out = save_summary(all_results, raw_path)
    typer.echo(f"\nRaw results : {raw_path}")
    typer.echo(f"Summary     : {summary_out}")

    if plot:
        plot_dir = summary_out.parent / "plots"
        df = load_summary_csv(summary_out)
        if df is not None:
            plot_kv_cache_latency(df, plot_dir / "kv_cache_latency.png")


if __name__ == "__main__":
    app()
