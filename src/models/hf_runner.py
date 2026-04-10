"""Baseline HuggingFace Transformers text-generation runner."""

from __future__ import annotations

import time
from threading import Thread
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from src.common.metrics import BenchmarkResult, Timer, compute_tokens_per_sec
from src.common.utils import get_device, peak_memory_mb, reset_peak_memory, set_seed


class HFRunner:
    """
    Loads a causal LM via HuggingFace Transformers and exposes a
    ``run()`` method that returns a populated BenchmarkResult.
    """

    def __init__(
        self,
        model_name: str,
        dtype: str = "float16",
        device_map: str = "auto",
        trust_remote_code: bool = False,
    ) -> None:
        self.model_name = model_name
        self._dtype = self._resolve_dtype(dtype)
        self._device_map = device_map
        self._trust_remote_code = trust_remote_code
        self._device = get_device()

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self._dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        use_cache: bool = True,
        batch_size: int = 1,
        seed: int = 42,
    ) -> BenchmarkResult:
        """
        Run generation for a single prompt (replicated to batch_size) and
        return a BenchmarkResult with measured latency / throughput metrics.
        """
        set_seed(seed)
        result = BenchmarkResult(
            runner_type="hf",
            model_name=self.model_name,
            quantization="none",
            use_cache=use_cache,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )

        try:
            prompts = [prompt] * batch_size
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self._device)

            result.prompt_length = inputs["input_ids"].shape[1]

            reset_peak_memory(self._device)

            # TTFT via streaming (single-sequence path)
            if batch_size == 1:
                ttft_ms, latency_ms, num_tokens = self._generate_with_ttft(
                    inputs, max_new_tokens=max_new_tokens, use_cache=use_cache
                )
            else:
                ttft_ms, latency_ms, num_tokens = self._generate_batch(
                    inputs, max_new_tokens=max_new_tokens, use_cache=use_cache
                )

            result.ttft_ms = ttft_ms
            result.latency_ms = latency_ms
            result.tokens_per_sec = compute_tokens_per_sec(num_tokens, latency_ms)
            result.peak_memory_mb = peak_memory_mb(self._device)
            result.success = True

        except Exception as exc:  # noqa: BLE001
            result.success = False
            result.error_message = str(exc)

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_with_ttft(
        self,
        inputs: dict[str, Any],
        max_new_tokens: int,
        use_cache: bool,
    ) -> tuple[float, float, int]:
        """Stream generation token-by-token; record TTFT on first token."""
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "use_cache": use_cache,
            "streamer": streamer,
            "do_sample": False,
        }

        first_token_time: list[float] = []

        def _generate() -> None:
            # torch.no_grad() is thread-local; set it inside the worker thread.
            with torch.no_grad():
                self.model.generate(**gen_kwargs)

        # Flush pending CUDA kernels so timing starts from a clean slate.
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()
        thread = Thread(target=_generate)
        thread.start()

        tokens: list[str] = []
        for token_text in streamer:
            if not first_token_time:
                first_token_time.append(time.perf_counter())
            tokens.append(token_text)

        thread.join()

        # Ensure all CUDA work has completed before recording the end time.
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end = time.perf_counter()

        latency_ms = (end - start) * 1_000
        ttft_ms = (
            (first_token_time[0] - start) * 1_000 if first_token_time else latency_ms
        )
        # Count streamed chunks as the approximate output token count.
        # This avoids re-tokenizing joined text, which can give different counts
        # due to tokenizer boundary effects when subword pieces are concatenated.
        num_tokens = len(tokens)
        return ttft_ms, latency_ms, num_tokens

    def _generate_batch(
        self,
        inputs: dict[str, Any],
        max_new_tokens: int,
        use_cache: bool,
    ) -> tuple[float, float, int]:
        """Non-streaming batch generation; TTFT approximated as latency."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        with torch.no_grad():
            with Timer() as t:
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    use_cache=use_cache,
                    do_sample=False,
                )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        latency_ms = t.elapsed_ms
        prompt_len = inputs["input_ids"].shape[1]
        num_tokens = int((output_ids.shape[1] - prompt_len) * output_ids.shape[0])
        return latency_ms, latency_ms, num_tokens  # ttft ≈ latency for batch

    @staticmethod
    def _resolve_dtype(dtype: str) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if dtype not in mapping:
            raise ValueError(f"Unsupported dtype '{dtype}'. Choose from {list(mapping)}")
        return mapping[dtype]
