"""CLI entry point: run a single benchmark configuration and print / save results.

Default output is written under ``data/results/single/<model_slug>/`` unless
``--output`` is supplied explicitly.

Usage
-----
python -m src.benchmarks.run_single \\
    --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
    --prompt "Explain transformers in one paragraph." \\
    --max-new-tokens 128 \\
    --warmup-runs 2 \\
    --runs 5
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from src.analysis.plot_results import load_summary_csv, plot_single_latency_profile
from src.benchmarks.executor import run_with_warmup
from src.common.logging import save_results, save_summary
from src.common.metrics import BenchmarkResult
from src.common.utils import model_slug, repo_root

app = typer.Typer(add_completion=False)


@app.command()
def main(
    model_name: str = typer.Option(
        ..., "--model-name", "-m", help="HuggingFace model ID"
    ),
    prompt: str = typer.Option(
        "Hello, who are you?", "--prompt", "-p", help="Input prompt text"
    ),
    runner: str = typer.Option(
        "hf",
        "--runner",
        "-r",
        help="Runner type: hf | hf_quantized | vllm",
    ),
    quantization: str = typer.Option(
        "none", "--quantization", "-q", help="Quantization: none | int8 | int4"
    ),
    max_new_tokens: int = typer.Option(128, "--max-new-tokens"),
    use_cache: bool = typer.Option(True, "--use-cache/--no-cache"),
    batch_size: int = typer.Option(1, "--batch-size"),
    dtype: str = typer.Option("float16", "--dtype"),
    output: str = typer.Option(
        "",
        "--output",
        "-o",
        help=(
            "Raw CSV output path.  Defaults to "
            "data/results/single/<model_slug>/single.csv"
        ),
    ),
    seed: int = typer.Option(42, "--seed"),
    warmup_runs: int = typer.Option(
        2, "--warmup-runs", help="Warmup iterations to discard before measuring"
    ),
    runs: int = typer.Option(
        5, "--runs", help="Number of measured iterations to record"
    ),
    json_output: bool = typer.Option(False, "--json", help="Print results as JSON array"),
) -> None:
    """Run a benchmark with warmup and repeated measured runs; save raw + summary + plot."""
    root = repo_root()

    # Derive default output path when the caller did not specify one.
    slug = model_slug(model_name)
    raw_csv = Path(output) if output else (
        root / "data" / "results" / "single" / slug / "single.csv"
    )

    r = _build_runner(runner, model_name, quantization, dtype)

    label = f"{model_name} | {runner} | cache={use_cache} | bs={batch_size}"
    run_fn = lambda: r.run(  # noqa: E731
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        use_cache=use_cache,
        batch_size=batch_size,
        seed=seed,
    )

    results = run_with_warmup(run_fn, warmup_runs=warmup_runs, measured_runs=runs, label=label)

    if json_output:
        print(json.dumps([res.to_dict() for res in results], indent=2))
    else:
        _print_summary(results)

    raw_path = save_results(results, raw_csv)
    summary_out = save_summary(results, raw_path)
    typer.echo(f"\nRaw results : {raw_path}")
    typer.echo(f"Summary     : {summary_out}")

    # Auto-generate latency profile plot.
    plot_path = summary_out.parent / "plots" / "latency_profile.png"
    df = load_summary_csv(summary_out)
    if df is not None:
        plot_single_latency_profile(df, plot_path)
        typer.echo(f"Plot        : {plot_path}")

    if not all(res.success for res in results):
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Runner construction (separated from execution so the object is built once)
# ---------------------------------------------------------------------------

def _build_runner(runner: str, model_name: str, quantization: str, dtype: str):
    """Construct and return the appropriate runner object."""
    if runner == "hf":
        from src.models.hf_runner import HFRunner
        return HFRunner(model_name=model_name, dtype=dtype)
    if runner == "hf_quantized":
        from src.models.hf_quantized_runner import HFQuantizedRunner
        if quantization == "none":
            quantization = "int8"
        return HFQuantizedRunner(model_name=model_name, quantization=quantization, dtype=dtype)
    if runner == "vllm":
        from src.models.vllm_runner import VLLMRunner
        return VLLMRunner(model_name=model_name, dtype=dtype)
    typer.echo(f"Unknown runner '{runner}'. Choose hf | hf_quantized | vllm", err=True)
    raise typer.Exit(code=2)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def _print_summary(results: list[BenchmarkResult]) -> None:
    successful = [r for r in results if r.success]
    if not results:
        return

    r0 = results[0]
    typer.echo(f"""
--- Benchmark Summary ({len(successful)}/{len(results)} runs succeeded) ---
Model        : {r0.model_name}
Runner       : {r0.runner_type}
Quantization : {r0.quantization}
use_cache    : {r0.use_cache}
Batch size   : {r0.batch_size}
Prompt len   : {r0.prompt_length} tokens
Max new tok  : {r0.max_new_tokens}""")

    if successful:
        ttfts = [r.ttft_ms for r in successful]
        lats = [r.latency_ms for r in successful]
        toks = [r.tokens_per_sec for r in successful]
        typer.echo(
            f"TTFT         : mean={_mean(ttfts):.1f} ms  "
            f"min={min(ttfts):.1f}  max={max(ttfts):.1f}\n"
            f"Latency      : mean={_mean(lats):.1f} ms  "
            f"min={min(lats):.1f}  max={max(lats):.1f}\n"
            f"Throughput   : mean={_mean(toks):.1f} tok/s\n"
            f"Peak memory  : {max(r.peak_memory_mb for r in successful):.1f} MB"
        )
    else:
        typer.echo("All runs failed.")
        for r in results:
            typer.echo(f"  error: {r.error_message}")

    typer.echo("")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    app()
