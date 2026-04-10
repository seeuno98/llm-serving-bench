"""Prompt loading utilities: YAML buckets, JSON lists, and plain text."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.common.utils import load_yaml


def load_prompts_from_yaml(
    path: str | Path,
    bucket: str | None = None,
) -> list[str]:
    """
    Load prompts from a YAML file structured as prompt buckets.

    Parameters
    ----------
    path   : path to prompts.yaml (see configs/prompts.yaml for schema)
    bucket : if given, return only that bucket's prompts (e.g. "short");
             if None, return all prompts across all buckets

    Returns
    -------
    List of prompt strings.
    """
    data = load_yaml(path)

    if bucket is not None:
        if bucket not in data:
            raise KeyError(
                f"Bucket '{bucket}' not found in {path}. "
                f"Available: {list(data.keys())}"
            )
        return _extract_prompts(data[bucket])

    all_prompts: list[str] = []
    for entry in data.values():
        all_prompts.extend(_extract_prompts(entry))
    return all_prompts


def load_prompts_from_json(path: str | Path) -> list[str]:
    """
    Load prompts from a JSON file.

    Accepts either a plain list of strings::

        ["prompt1", "prompt2"]

    or a list of objects with a ``"text"`` or ``"prompt"`` key::

        [{"text": "prompt1"}, {"prompt": "prompt2"}]
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    with path.open() as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data).__name__}")

    prompts: list[str] = []
    for item in data:
        if isinstance(item, str):
            prompts.append(item)
        elif isinstance(item, dict):
            text = item.get("text") or item.get("prompt")
            if text is None:
                raise ValueError(
                    f"Prompt object missing 'text' or 'prompt' key: {item}"
                )
            prompts.append(str(text))
        else:
            raise ValueError(f"Unexpected prompt item type: {type(item)}")

    return prompts


def load_prompts(path: str | Path, bucket: str | None = None) -> list[str]:
    """
    Auto-detect format (YAML or JSON) and load prompts.

    Parameters
    ----------
    path   : path to a .yaml / .yml or .json prompt file
    bucket : YAML bucket name (ignored for JSON files)
    """
    path = Path(path)
    if path.suffix in {".yaml", ".yml"}:
        return load_prompts_from_yaml(path, bucket=bucket)
    if path.suffix == ".json":
        return load_prompts_from_json(path)
    raise ValueError(
        f"Unsupported prompt file extension '{path.suffix}'. Use .yaml or .json"
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_prompts(bucket_entry: Any) -> list[str]:
    """Pull the prompt list out of a bucket dict or plain list."""
    if isinstance(bucket_entry, list):
        return [str(p) for p in bucket_entry]
    if isinstance(bucket_entry, dict):
        prompts = bucket_entry.get("prompts", [])
        return [str(p) for p in prompts]
    raise ValueError(f"Unexpected bucket entry type: {type(bucket_entry)}")
