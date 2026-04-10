"""HuggingFace runner with bitsandbytes 8-bit / 4-bit quantization."""

from __future__ import annotations

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.common.metrics import BenchmarkResult
from src.common.utils import get_device, peak_memory_mb, reset_peak_memory, set_seed
from src.models.hf_runner import HFRunner


_VALID_QUANT = {"int8", "int4"}


class HFQuantizedRunner(HFRunner):
    """
    Loads a causal LM with bitsandbytes INT8 or INT4 quantization.

    Parameters
    ----------
    model_name       : HuggingFace model ID
    quantization     : "int8" or "int4"
    dtype            : base compute dtype (used for int4 bnb_4bit_compute_dtype)
    trust_remote_code: pass-through to from_pretrained
    """

    def __init__(
        self,
        model_name: str,
        quantization: str = "int8",
        dtype: str = "float16",
        trust_remote_code: bool = False,
    ) -> None:
        if quantization not in _VALID_QUANT:
            raise ValueError(
                f"quantization must be one of {_VALID_QUANT}, got '{quantization}'"
            )

        self.model_name = model_name
        self._quantization = quantization
        self._trust_remote_code = trust_remote_code
        self._device = get_device()
        self._dtype = self._resolve_dtype(dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = self._build_bnb_config(quantization, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()

    # ------------------------------------------------------------------

    def run(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        use_cache: bool = True,
        batch_size: int = 1,
        seed: int = 42,
    ) -> BenchmarkResult:
        """Same interface as HFRunner.run(); tags quantization in the result."""
        result = super().run(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
            batch_size=batch_size,
            seed=seed,
        )
        result.runner_type = "hf_quantized"
        result.quantization = self._quantization
        return result

    # ------------------------------------------------------------------

    @staticmethod
    def _build_bnb_config(quantization: str, dtype: str) -> BitsAndBytesConfig:
        import torch

        compute_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(dtype, torch.float16)

        if quantization == "int8":
            return BitsAndBytesConfig(load_in_8bit=True)
        # int4
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
