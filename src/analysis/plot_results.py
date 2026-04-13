"""Shared plotting utilities for benchmark summary CSVs.

All plot functions accept a summary DataFrame (the ``*_summary.csv`` files
produced by ``save_summary()``) and an output Path.  They are intentionally
free of side effects beyond writing the PNG file so callers can compose them.

Can also be run as a CLI to regenerate plots from an existing summary file::

    python -m src.analysis.plot_results --input data/results/baseline/<slug>/baseline_summary.csv
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.common.utils import ensure_dir

app = typer.Typer(add_completion=False)


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def load_summary_csv(path: Path):  # -> pd.DataFrame | None
    """
    Load a summary CSV; return None if the file is missing or unreadable.

    Prints a helpful message instead of raising so callers can skip plots
    gracefully.
    """
    if not path.exists():
        print(f"Summary file not found: {path}")
        return None
    try:
        import pandas as pd
        return pd.read_csv(path)
    except Exception as exc:
        print(f"Could not read {path}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def infer_experiment_type(summary_path: Path) -> str:
    """
    Infer the experiment type from the summary filename.

    Returns one of ``"single"``, ``"matrix"``, ``"baseline"``, or ``"unknown"``.
    """
    name = summary_path.name
    if "single_summary" in name:
        return "single"
    if "matrix_summary" in name:
        return "matrix"
    if "baseline_summary" in name or "kv_cache_summary" in name:
        return "baseline"
    return "unknown"


def default_plot_dir(summary_path: Path) -> Path:
    """Return the ``plots/`` directory adjacent to a summary CSV."""
    return summary_path.parent / "plots"


# ---------------------------------------------------------------------------
# Plot: KV-cache latency vs prompt length
# ---------------------------------------------------------------------------

def plot_kv_cache_latency(summary_df, out_path: Path) -> None:
    """
    Line plot of mean latency vs prompt length, one series per use_cache value.

    Filters to ``batch_size == 1`` and ``quantization == "none"`` before
    plotting.  Draws a shaded band between min and max latency across repeated
    runs.  Skips gracefully if the filtered DataFrame is empty.
    """
    import matplotlib.pyplot as plt

    df = summary_df[
        (summary_df["batch_size"] == 1) & (summary_df["quantization"] == "none")
    ].copy()

    if df.empty:
        print(
            "plot_kv_cache_latency: no rows match batch_size=1 & quantization='none'"
            " — skipping"
        )
        return

    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(8, 5))

    for cache_val, grp in df.groupby("use_cache"):
        grp = grp.sort_values("prompt_length")
        label = "use_cache=True" if cache_val else "use_cache=False"
        ax.plot(grp["prompt_length"], grp["latency_ms_mean"], marker="o", label=label)
        # Shaded band shows run-to-run variance across repeated measurements.
        if "latency_ms_min" in grp.columns and "latency_ms_max" in grp.columns:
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


# ---------------------------------------------------------------------------
# Plot: throughput vs batch size
# ---------------------------------------------------------------------------

def plot_throughput_vs_batch(summary_df, out_path: Path) -> None:
    """
    Line plot of tokens/sec vs batch size, one series per use_cache value.

    Filters to ``quantization == "none"`` then selects the longest prompt
    length present (to show throughput at the most demanding workload).
    Skips gracefully if the filtered DataFrame is empty.
    """
    import matplotlib.pyplot as plt

    df = summary_df[summary_df["quantization"] == "none"].copy()
    if df.empty:
        print("plot_throughput_vs_batch: no rows with quantization='none' — skipping")
        return

    max_prompt_len = df["prompt_length"].max()
    df = df[df["prompt_length"] == max_prompt_len]
    if df.empty:
        print("plot_throughput_vs_batch: filtered data is empty — skipping")
        return

    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(8, 5))

    for cache_val, grp in df.groupby("use_cache"):
        grp = grp.sort_values("batch_size")
        label = "use_cache=True" if cache_val else "use_cache=False"
        ax.plot(grp["batch_size"], grp["tokens_per_sec_mean"], marker="o", label=label)

    ax.set_xlabel("Batch size")
    ax.set_ylabel("Tokens / sec")
    ax.set_title(f"Throughput vs batch size  (prompt_length={max_prompt_len})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot: single-config latency profile
# ---------------------------------------------------------------------------

def plot_single_latency_profile(summary_df, out_path: Path) -> None:
    """
    Bar chart of TTFT and total latency for a single-config benchmark.

    Annotates tokens/sec in the figure corner.  Uses only the first summary
    row; prints a warning if multiple rows are present so the caller is aware.
    """
    import matplotlib.pyplot as plt

    if summary_df is None or summary_df.empty:
        print("plot_single_latency_profile: summary is empty — skipping")
        return

    if len(summary_df) > 1:
        print(
            "plot_single_latency_profile: multiple config rows found; "
            "using the first row only"
        )

    row = summary_df.iloc[0]
    ttft = float(row.get("ttft_ms_mean", 0))
    latency = float(row.get("latency_ms_mean", 0))
    tps = float(row.get("tokens_per_sec_mean", 0))
    model_name = str(row.get("model_name", ""))

    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(["TTFT", "Total latency"], [ttft, latency],
                  color=["tab:orange", "tab:blue"])
    ax.bar_label(bars, fmt="%.1f ms", padding=3)
    ax.set_ylabel("Time (ms)")

    title = "Single benchmark latency profile"
    if model_name:
        title += f"\n{model_name}"
    ax.set_title(title)

    ax.text(
        0.98, 0.98,
        f"{tps:.1f} tok/s",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=10, color="gray",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@app.command()
def main(
    input: Path = typer.Option(
        ..., "--input", exists=True, file_okay=True, dir_okay=False,
        help="Path to a *_summary.csv file",
    ),
) -> None:
    """Generate plots from a summary CSV, inferring experiment type from the filename."""
    df = load_summary_csv(input)
    if df is None:
        raise typer.Exit(code=1)

    exp_type = infer_experiment_type(input)
    plot_dir = default_plot_dir(input)

    if exp_type == "unknown":
        print(
            f"Warning: could not infer experiment type from '{input.name}'. "
            "Attempting KV-cache plot."
        )
        plot_kv_cache_latency(df, plot_dir / "kv_cache_latency.png")

    elif exp_type == "single":
        plot_single_latency_profile(df, plot_dir / "latency_profile.png")

    elif exp_type == "matrix":
        plot_kv_cache_latency(df, plot_dir / "kv_cache_latency.png")
        plot_throughput_vs_batch(df, plot_dir / "throughput_vs_batch.png")

    elif exp_type == "baseline":
        plot_kv_cache_latency(df, plot_dir / "kv_cache_latency.png")


if __name__ == "__main__":
    app()
