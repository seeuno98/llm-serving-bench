"""Result logging: append benchmark rows to CSV or Parquet files."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from src.common.metrics import BenchmarkResult
from src.common.utils import ensure_dir


def save_results(
    results: Sequence[BenchmarkResult],
    output_path: str | Path,
    fmt: str = "csv",
) -> Path:
    """
    Persist a list of BenchmarkResult objects to disk.

    Appends to an existing file so incremental runs accumulate in one place.

    Parameters
    ----------
    results     : list of BenchmarkResult instances
    output_path : destination file path
    fmt         : "csv" or "parquet"

    Returns
    -------
    Resolved Path of the written file.
    """
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    df_new = pd.DataFrame([r.to_dict() for r in results])

    if fmt == "parquet":
        _append_parquet(df_new, output_path)
    else:
        _append_csv(df_new, output_path)

    return output_path.resolve()


def _append_csv(df_new: pd.DataFrame, path: Path) -> None:
    if path.exists():
        df_new.to_csv(path, mode="a", header=False, index=False)
    else:
        df_new.to_csv(path, index=False)


def _append_parquet(df_new: pd.DataFrame, path: Path) -> None:
    if path.exists():
        df_existing = pd.read_parquet(path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_combined.to_parquet(path, index=False)
    else:
        df_new.to_parquet(path, index=False)


def save_summary(
    results: Sequence[BenchmarkResult],
    raw_path: str | Path,
) -> Path:
    """
    Aggregate *results* and write a summary CSV next to the raw file.

    The summary path is derived from *raw_path* by appending ``_summary``
    before the extension (e.g. ``baseline.csv`` → ``baseline_summary.csv``).
    Failed runs are excluded from numeric stats but counted in success_rate.

    Returns
    -------
    Resolved Path of the written summary file.
    """
    from src.common.aggregation import aggregate_results, summary_path

    raw_path = Path(raw_path)
    df = pd.DataFrame([r.to_dict() for r in results])
    summary_df = aggregate_results(df)
    out = summary_path(raw_path)
    ensure_dir(out.parent)
    summary_df.to_csv(out, index=False)
    return out.resolve()


def load_results(path: str | Path) -> pd.DataFrame:
    """Load a previously saved results file (CSV or Parquet) into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)
