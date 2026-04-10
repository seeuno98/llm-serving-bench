"""Unit tests for src/benchmarks/prompts.py."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from src.benchmarks.prompts import (
    load_prompts,
    load_prompts_from_json,
    load_prompts_from_yaml,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def prompts_yaml(tmp_path: Path) -> Path:
    content = textwrap.dedent("""\
        short:
          target_tokens: 64
          prompts:
            - "What is AI?"
            - "Define ML."
        medium:
          target_tokens: 256
          prompts:
            - "Explain transformers in detail."
    """)
    p = tmp_path / "prompts.yaml"
    p.write_text(content)
    return p


@pytest.fixture()
def prompts_json_strings(tmp_path: Path) -> Path:
    data = ["First prompt.", "Second prompt.", "Third prompt."]
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps(data))
    return p


@pytest.fixture()
def prompts_json_objects(tmp_path: Path) -> Path:
    data = [
        {"text": "Prompt one."},
        {"prompt": "Prompt two."},
    ]
    p = tmp_path / "prompts_obj.json"
    p.write_text(json.dumps(data))
    return p


# ---------------------------------------------------------------------------
# YAML loader tests
# ---------------------------------------------------------------------------

class TestLoadPromptsFromYaml:
    def test_load_bucket(self, prompts_yaml: Path):
        prompts = load_prompts_from_yaml(prompts_yaml, bucket="short")
        assert prompts == ["What is AI?", "Define ML."]

    def test_load_all_buckets(self, prompts_yaml: Path):
        prompts = load_prompts_from_yaml(prompts_yaml)
        assert len(prompts) == 3
        assert "What is AI?" in prompts
        assert "Explain transformers in detail." in prompts

    def test_missing_bucket_raises(self, prompts_yaml: Path):
        with pytest.raises(KeyError, match="nonexistent"):
            load_prompts_from_yaml(prompts_yaml, bucket="nonexistent")

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_prompts_from_yaml(tmp_path / "missing.yaml")


# ---------------------------------------------------------------------------
# JSON loader tests
# ---------------------------------------------------------------------------

class TestLoadPromptsFromJson:
    def test_load_string_list(self, prompts_json_strings: Path):
        prompts = load_prompts_from_json(prompts_json_strings)
        assert prompts == ["First prompt.", "Second prompt.", "Third prompt."]

    def test_load_object_list(self, prompts_json_objects: Path):
        prompts = load_prompts_from_json(prompts_json_objects)
        assert prompts == ["Prompt one.", "Prompt two."]

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_prompts_from_json(tmp_path / "missing.json")

    def test_non_list_raises(self, tmp_path: Path):
        p = tmp_path / "bad.json"
        p.write_text('{"key": "value"}')
        with pytest.raises(ValueError, match="Expected a JSON list"):
            load_prompts_from_json(p)

    def test_object_missing_key_raises(self, tmp_path: Path):
        p = tmp_path / "badobj.json"
        p.write_text('[{"wrong_key": "value"}]')
        with pytest.raises(ValueError, match="missing 'text' or 'prompt'"):
            load_prompts_from_json(p)


# ---------------------------------------------------------------------------
# Auto-detect loader
# ---------------------------------------------------------------------------

class TestLoadPrompts:
    def test_yaml_dispatch(self, prompts_yaml: Path):
        prompts = load_prompts(prompts_yaml, bucket="medium")
        assert prompts == ["Explain transformers in detail."]

    def test_json_dispatch(self, prompts_json_strings: Path):
        prompts = load_prompts(prompts_json_strings)
        assert len(prompts) == 3

    def test_unsupported_extension_raises(self, tmp_path: Path):
        p = tmp_path / "prompts.txt"
        p.write_text("hello")
        with pytest.raises(ValueError, match="Unsupported prompt file extension"):
            load_prompts(p)
