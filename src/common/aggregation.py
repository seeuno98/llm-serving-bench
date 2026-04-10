"""Aggregation utilities: summarise repeated benchmark runs into per-config stats."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from src.common.metrics import BenchmarkResult


# Columns that identify a unique benchmark configuration.
GROUP_KEYS: list[str] = [
    "runner_type",
    "model_name",
    "quantization",
    "use_cache",
    "batch_size",
    "prompt_length",
    "max_new_tokens",
]


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-run rows into one summary row per unique config.

    Statistics are computed over *successful* runs only.  A summary row is
    still emitted when all runs for a config fail; numeric columns will be
    NaN in that case.  This makes it easy to add p95/p99 columns later by
    extending the per-column stat list.

    Parameters
    ----------
    df : raw per-run DataFrame whose columns match BenchmarkResult fields

    Returns
    -------
    Summary DataFrame — one row per (runner_type, model_name, quantization,
    use_cache, batch_size, prompt_length, max_new_tokens) combination.
    """
    if df.empty:
        return pd.DataFrame()

    rows: list[dict] = []

    for _, group in df.groupby(GROUP_KEYS, sort=False, dropna=False):
        successful = group[group["success"] == True]  # noqa: E712

        row: dict = {k: group.iloc[0][k] for k in GROUP_KEYS}
        row["num_runs"] = len(group)
        row["success_rate"] = len(successful) / len(group)

        if not successful.empty:
            for col in ("ttft_ms", "latency_ms"):
                s = successful[col]
                row[f"{col}_mean"] = s.mean()
                row[f"{col}_median"] = s.median()
                row[f"{col}_min"] = s.min()
                row[f"{col}_max"] = s.max()
            row["tokens_per_sec_mean"] = successful["tokens_per_sec"].mean()
            row["tokens_per_sec_median"] = successful["tokens_per_sec"].median()
            row["peak_memory_mb_max"] = successful["peak_memory_mb"].max()
        else:
            for col in ("ttft_ms", "latency_ms"):
                for stat in ("mean", "median", "min", "max"):
                    row[f"{col}_{stat}"] = float("nan")
            row["tokens_per_sec_mean"] = float("nan")
            row["tokens_per_sec_median"] = float("nan")
            row["peak_memory_mb_max"] = float("nan")

        rows.append(row)

    return pd.DataFrame(rows)


def summary_path(raw_path: Path) -> Path:
    """
    Return the summary CSV path that corresponds to a raw results path.

    Example
    -------
    ``data/results/baseline.csv`` → ``data/results/baseline_summary.csv``
    """
    return raw_path.parent / f"{raw_path.stem}_summary{raw_path.suffix}"
