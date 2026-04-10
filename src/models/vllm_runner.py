"""Optional vLLM backend runner.

Install vLLM separately before using this module::

    pip install vllm

The module imports vLLM lazily so the rest of the benchmark suite works
even when vLLM is not installed.
"""

from __future__ import annotations

import time
from typing import Any

from src.common.metrics import BenchmarkResult, compute_tokens_per_sec
from src.common.utils import peak_memory_mb, reset_peak_memory, set_seed


class VLLMRunner:
    """
    Text-generation runner backed by vLLM's offline LLM engine.

    Parameters
    ----------
    model_name       : HuggingFace model ID
    dtype            : dtype string passed to vLLM (e.g. "float16")
    max_model_len    : maximum context length; passed to vLLM LLM()
    gpu_memory_utilization : fraction of GPU memory vLLM may use
    """

    def __init__(
        self,
        model_name: str,
        dtype: str = "float16",
        max_model_len: int = 2048,
        gpu_memory_utilization: float = 0.90,
    ) -> None:
        try:
            from vllm import LLM, SamplingParams  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "vLLM is not installed. Run: pip install vllm"
            ) from exc

        from vllm import LLM

        self.model_name = model_name
        self._max_model_len = max_model_len

        self._llm = LLM(
            model=model_name,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )

    # ------------------------------------------------------------------

    def run(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        use_cache: bool = True,
        batch_size: int = 1,
        seed: int = 42,
    ) -> BenchmarkResult:
        """Run generation and return a BenchmarkResult."""
        from vllm import SamplingParams

        set_seed(seed)
        result = BenchmarkResult(
            runner_type="vllm",
            model_name=self.model_name,
            quantization="none",
            use_cache=use_cache,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )

        try:
            prompts = [prompt] * batch_size
            sampling_params = SamplingParams(
                max_tokens=max_new_tokens,
                temperature=0.0,
                seed=seed,
            )

            reset_peak_memory("cuda")
            start = time.perf_counter()
            outputs = self._llm.generate(prompts, sampling_params)
            latency_ms = (time.perf_counter() - start) * 1_000

            # vLLM does not expose per-token timestamps in offline mode;
            # approximate TTFT as latency / (num_output_tokens + 1)
            num_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
            ttft_ms = latency_ms / max(num_tokens, 1)

            result.prompt_length = len(outputs[0].prompt_token_ids)
            result.ttft_ms = ttft_ms
            result.latency_ms = latency_ms
            result.tokens_per_sec = compute_tokens_per_sec(num_tokens, latency_ms)
            result.peak_memory_mb = peak_memory_mb("cuda")
            result.success = True

        except Exception as exc:  # noqa: BLE001
            result.success = False
            result.error_message = str(exc)

        return result
