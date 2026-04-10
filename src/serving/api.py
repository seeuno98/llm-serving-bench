"""FastAPI inference server.

Startup
-------
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

Configure the model via environment variables:

    MODEL_NAME=TinyLlama/TinyLlama-1.1B-Chat-v1.0
    MODEL_DTYPE=float16
    MODEL_DEVICE_MAP=auto
"""

from __future__ import annotations

import os
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.common.metrics import compute_tokens_per_sec
from src.common.utils import get_device
from src.serving.schemas import GenerateRequest, GenerateResponse, HealthResponse

app = FastAPI(
    title="llm-serving-bench API",
    description="Minimal inference server for LLM benchmarking.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model lifecycle
# ---------------------------------------------------------------------------

_runner = None  # lazy-loaded on first request


def _get_runner():
    global _runner
    if _runner is not None:
        return _runner

    model_name = os.getenv(
        "MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )
    dtype = os.getenv("MODEL_DTYPE", "float16")
    device_map = os.getenv("MODEL_DEVICE_MAP", "auto")

    from src.models.hf_runner import HFRunner

    _runner = HFRunner(model_name=model_name, dtype=dtype, device_map=device_map)
    return _runner


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check — loads the model on first call."""
    runner = _get_runner()
    return HealthResponse(
        status="ok",
        model_name=runner.model_name,
        device=get_device(),
    )


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    """Run text generation and return structured metrics alongside the output."""
    runner = _get_runner()

    # Run generation via the HFRunner (single-sequence path for TTFT)
    result = runner.run(
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        use_cache=req.use_cache,
        batch_size=1,
        seed=req.seed,
    )

    if not result.success:
        raise HTTPException(status_code=500, detail=result.error_message)

    # Re-run to get the generated text (runner.run only returns metrics)
    import torch
    from src.common.utils import set_seed

    set_seed(req.seed)
    inputs = runner.tokenizer(req.prompt, return_tensors="pt").to(runner._device)
    with torch.no_grad():
        output_ids = runner.model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            use_cache=req.use_cache,
            do_sample=req.do_sample,
            temperature=req.temperature if req.do_sample else 1.0,
            top_p=req.top_p if req.do_sample else 1.0,
        )
    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][prompt_len:]
    text = runner.tokenizer.decode(generated_ids, skip_special_tokens=True)
    output_len = len(generated_ids)

    return GenerateResponse(
        text=text,
        prompt_length=prompt_len,
        output_length=output_len,
        ttft_ms=result.ttft_ms,
        latency_ms=result.latency_ms,
        tokens_per_sec=result.tokens_per_sec,
        model_name=runner.model_name,
        success=True,
    )
