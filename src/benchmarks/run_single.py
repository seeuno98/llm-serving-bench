"""CLI entry point: run a single benchmark configuration and print / save results.

Usage
-----
python -m src.benchmarks.run_single \\
    --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
    --prompt "Explain transformers in one paragraph." \\
    --max-new-tokens 128 \\
    --output data/results/single.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from src.common.logging import save_results
from src.common.metrics import BenchmarkResult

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
    output: str = typer.Option("", "--output", "-o", help="Path to output CSV/parquet"),
    seed: int = typer.Option(42, "--seed"),
    json_output: bool = typer.Option(False, "--json", help="Print result as JSON"),
) -> None:
    """Run a single generation benchmark and optionally save to CSV."""
    result = _build_and_run(
        runner=runner,
        model_name=model_name,
        quantization=quantization,
        dtype=dtype,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        use_cache=use_cache,
        batch_size=batch_size,
        seed=seed,
    )

    if json_output:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        _print_result(result)

    if output:
        path = save_results([result], output)
        typer.echo(f"\nResult saved to: {path}")

    if not result.success:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------

def _build_and_run(
    runner: str,
    model_name: str,
    quantization: str,
    dtype: str,
    prompt: str,
    max_new_tokens: int,
    use_cache: bool,
    batch_size: int,
    seed: int,
) -> BenchmarkResult:
    if runner == "hf":
        from src.models.hf_runner import HFRunner
        r = HFRunner(model_name=model_name, dtype=dtype)
    elif runner == "hf_quantized":
        from src.models.hf_quantized_runner import HFQuantizedRunner
        if quantization == "none":
            quantization = "int8"
        r = HFQuantizedRunner(model_name=model_name, quantization=quantization, dtype=dtype)
    elif runner == "vllm":
        from src.models.vllm_runner import VLLMRunner
        r = VLLMRunner(model_name=model_name, dtype=dtype)
    else:
        typer.echo(f"Unknown runner '{runner}'. Choose hf | hf_quantized | vllm", err=True)
        raise typer.Exit(code=2)

    return r.run(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        use_cache=use_cache,
        batch_size=batch_size,
        seed=seed,
    )


def _print_result(r: BenchmarkResult) -> None:
    status = "OK" if r.success else f"FAILED: {r.error_message}"
    typer.echo(f"""
--- Benchmark Result ---
Model        : {r.model_name}
Runner       : {r.runner_type}
Quantization : {r.quantization}
use_cache    : {r.use_cache}
Batch size   : {r.batch_size}
Prompt len   : {r.prompt_length} tokens
Max new tok  : {r.max_new_tokens}
TTFT         : {r.ttft_ms:.1f} ms
Latency      : {r.latency_ms:.1f} ms
Throughput   : {r.tokens_per_sec:.1f} tok/s
Peak memory  : {r.peak_memory_mb:.1f} MB
Status       : {status}
""")


if __name__ == "__main__":
    app()
