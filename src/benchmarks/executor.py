"""Reusable benchmark execution helper: warmup + repeated measured runs."""

from __future__ import annotations

from typing import Callable

from src.common.metrics import BenchmarkResult


def run_with_warmup(
    run_fn: Callable[[], BenchmarkResult],
    warmup_runs: int = 2,
    measured_runs: int = 5,
    label: str = "",
) -> list[BenchmarkResult]:
    """
    Execute warm-up iterations (discarded), then measured iterations.

    Warmup runs prime the GPU, fill caches, and flush JIT compilation so
    that first-run overhead does not inflate reported latency.  Benchmark
    conclusions should always be drawn from the measured runs, not a single
    cold execution.

    Parameters
    ----------
    run_fn        : zero-argument callable returning one BenchmarkResult
    warmup_runs   : number of warm-up iterations to execute and discard
    measured_runs : number of iterations to record and return
    label         : short config description included in the progress line

    Returns
    -------
    List of BenchmarkResult from the measured runs only.
    """
    suffix = f" for {label}" if label else ""
    print(f"Running {warmup_runs} warmup run(s) and {measured_runs} measured run(s){suffix}")

    for _ in range(warmup_runs):
        run_fn()

    results: list[BenchmarkResult] = []
    for i in range(measured_runs):
        result = run_fn()
        results.append(result)
        if result.success:
            print(f"  run {i + 1}/{measured_runs}: {result.latency_ms:.0f} ms  "
                  f"{result.tokens_per_sec:.1f} tok/s")
        else:
            print(f"  run {i + 1}/{measured_runs}: FAILED — {result.error_message}")

    return results
