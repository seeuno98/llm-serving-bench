"""Metrics schema and collection helpers for LLM benchmark runs."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional


@dataclass
class BenchmarkResult:
    """Flat record saved for every benchmark run."""

    # Identification
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    runner_type: str = ""          # hf | hf_quantized | vllm
    model_name: str = ""

    # Configuration
    quantization: str = "none"     # none | int8 | int4
    use_cache: bool = True
    batch_size: int = 1
    prompt_length: int = 0         # input token count
    max_new_tokens: int = 128

    # Measured metrics
    ttft_ms: float = 0.0           # time to first token (ms)
    latency_ms: float = 0.0        # total generation wall-clock (ms)
    tokens_per_sec: float = 0.0    # output tokens / latency_s
    peak_memory_mb: float = 0.0    # peak GPU or CPU memory (MB)

    # Status
    success: bool = True
    error_message: str = ""

    def to_dict(self) -> dict:
        """Return a flat dict suitable for pandas / CSV serialisation."""
        return asdict(self)


class Timer:
    """Context manager for millisecond-resolution wall-clock timing."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1_000


class FirstTokenTimer:
    """
    Tracks time-to-first-token during streaming generation.

    Usage
    -----
    timer = FirstTokenTimer()
    timer.start()
    for token in streamer:
        timer.record_first_token()   # no-op after first call
        ...
    ttft_ms = timer.ttft_ms
    """

    def __init__(self) -> None:
        self._start: float = 0.0
        self._first_token_time: Optional[float] = None

    def start(self) -> None:
        self._start = time.perf_counter()
        self._first_token_time = None

    def record_first_token(self) -> None:
        """Record the wall-clock time when the first output token is emitted."""
        if self._first_token_time is None:
            self._first_token_time = time.perf_counter()

    @property
    def ttft_ms(self) -> float:
        """Return TTFT in milliseconds, or 0 if the first token was never recorded."""
        if self._first_token_time is None:
            return 0.0
        return (self._first_token_time - self._start) * 1_000


def compute_tokens_per_sec(num_output_tokens: int, latency_ms: float) -> float:
    """Return output tokens per second; 0.0 when latency is zero."""
    if latency_ms <= 0:
        return 0.0
    return num_output_tokens / (latency_ms / 1_000)
