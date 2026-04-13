"""Shared utilities: config loading, device detection, seed management."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r") as fh:
        return yaml.safe_load(fh) or {}


def load_model_config(config_path: str | Path, model_key: str) -> dict[str, Any]:
    """
    Load a single model entry from a model_configs.yaml file.

    Parameters
    ----------
    config_path : path to model_configs.yaml
    model_key   : key inside the YAML (e.g. "tinyllama")

    Raises
    ------
    KeyError if the model key is not present.
    """
    configs = load_yaml(config_path)
    if model_key not in configs:
        available = list(configs.keys())
        raise KeyError(
            f"Model key '{model_key}' not found in {config_path}. "
            f"Available keys: {available}"
        )
    return configs[model_key]


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------

def get_device() -> str:
    """Return 'cuda' if available, else 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def peak_memory_mb(device: str = "cuda") -> float:
    """
    Return peak allocated memory in MB.

    Falls back to 0.0 on CPU or when CUDA is unavailable.
    """
    import torch
    if device == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def reset_peak_memory(device: str = "cuda") -> None:
    """Reset CUDA peak memory stats."""
    import torch
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    import torch
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist; return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def repo_root() -> Path:
    """Return the repository root (parent of this file's src/ directory)."""
    return Path(__file__).resolve().parents[2]


def model_slug(model_name: str) -> str:
    """
    Convert a HuggingFace model name into a filesystem-safe slug.

    The organisation prefix (everything before the last ``/``) is dropped so
    that the slug stays short and unambiguous on disk.

    Examples
    --------
    >>> model_slug("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    'tinyllama-1.1b-chat-v1.0'
    >>> model_slug("microsoft/phi-2")
    'phi-2'
    >>> model_slug("mistralai/Mistral-7B-Instruct-v0.2")
    'mistral-7b-instruct-v0.2'
    """
    import re

    name = model_name.split("/")[-1]   # drop org prefix
    name = name.lower()
    name = name.replace(" ", "-")
    name = re.sub(r"-+", "-", name)    # collapse consecutive dashes
    return name.strip("-")
