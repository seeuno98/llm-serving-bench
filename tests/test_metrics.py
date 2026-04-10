"""Unit tests for src/common/metrics.py."""

from __future__ import annotations

import time

import pytest

from src.common.metrics import (
    BenchmarkResult,
    FirstTokenTimer,
    Timer,
    compute_tokens_per_sec,
)


# ---------------------------------------------------------------------------
# BenchmarkResult
# ---------------------------------------------------------------------------

class TestBenchmarkResult:
    def test_defaults(self):
        r = BenchmarkResult()
        assert r.runner_type == ""
        assert r.quantization == "none"
        assert r.use_cache is True
        assert r.batch_size == 1
        assert r.success is True
        assert r.error_message == ""

    def test_to_dict_has_all_fields(self):
        r = BenchmarkResult(runner_type="hf", model_name="test-model")
        d = r.to_dict()
        expected_keys = {
            "timestamp", "runner_type", "model_name", "quantization",
            "use_cache", "batch_size", "prompt_length", "max_new_tokens",
            "ttft_ms", "latency_ms", "tokens_per_sec", "peak_memory_mb",
            "success", "error_message",
        }
        assert expected_keys == set(d.keys())

    def test_to_dict_values(self):
        r = BenchmarkResult(
            runner_type="vllm",
            model_name="my-model",
            quantization="int8",
            use_cache=False,
            batch_size=4,
            ttft_ms=12.5,
            latency_ms=300.0,
            tokens_per_sec=42.7,
            success=True,
        )
        d = r.to_dict()
        assert d["runner_type"] == "vllm"
        assert d["quantization"] == "int8"
        assert d["use_cache"] is False
        assert d["batch_size"] == 4
        assert d["ttft_ms"] == pytest.approx(12.5)

    def test_timestamp_is_set(self):
        r = BenchmarkResult()
        assert r.timestamp != ""
        # ISO 8601 — should contain a 'T' separator
        assert "T" in r.timestamp


# ---------------------------------------------------------------------------
# Timer
# ---------------------------------------------------------------------------

class TestTimer:
    def test_measures_elapsed(self):
        with Timer() as t:
            time.sleep(0.05)
        assert t.elapsed_ms >= 40  # generous lower bound

    def test_elapsed_is_zero_before_exit(self):
        t = Timer()
        t.__enter__()
        # elapsed_ms is only set in __exit__, so it's 0 before
        assert t.elapsed_ms == 0.0
        t.__exit__(None, None, None)
        assert t.elapsed_ms > 0


# ---------------------------------------------------------------------------
# FirstTokenTimer
# ---------------------------------------------------------------------------

class TestFirstTokenTimer:
    def test_ttft_zero_if_no_first_token(self):
        t = FirstTokenTimer()
        t.start()
        assert t.ttft_ms == 0.0

    def test_ttft_recorded_on_first_call(self):
        t = FirstTokenTimer()
        t.start()
        time.sleep(0.03)
        t.record_first_token()
        assert t.ttft_ms >= 20  # generous lower bound

    def test_subsequent_calls_ignored(self):
        t = FirstTokenTimer()
        t.start()
        time.sleep(0.02)
        t.record_first_token()
        ttft_first = t.ttft_ms
        time.sleep(0.05)
        t.record_first_token()  # should be a no-op
        assert t.ttft_ms == pytest.approx(ttft_first, rel=0.1)


# ---------------------------------------------------------------------------
# compute_tokens_per_sec
# ---------------------------------------------------------------------------

class TestComputeTokensPerSec:
    def test_basic(self):
        # 100 tokens in 2000 ms = 50 tok/s
        assert compute_tokens_per_sec(100, 2000.0) == pytest.approx(50.0)

    def test_zero_latency_returns_zero(self):
        assert compute_tokens_per_sec(100, 0.0) == 0.0

    def test_negative_latency_returns_zero(self):
        assert compute_tokens_per_sec(100, -1.0) == 0.0

    def test_zero_tokens(self):
        assert compute_tokens_per_sec(0, 1000.0) == 0.0
