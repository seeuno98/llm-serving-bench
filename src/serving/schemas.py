"""Pydantic request/response models for the FastAPI serving layer."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Input prompt text")
    max_new_tokens: int = Field(128, ge=1, le=4096, description="Max output tokens")
    use_cache: bool = Field(True, description="Enable KV-cache")
    do_sample: bool = Field(False, description="Sampling vs greedy decoding")
    temperature: float = Field(1.0, ge=0.0, le=10.0, description="Sampling temperature")
    top_p: float = Field(1.0, ge=0.0, le=1.0, description="Nucleus sampling p")
    seed: int = Field(42, description="Random seed for reproducibility")


class GenerateResponse(BaseModel):
    text: str = Field(..., description="Generated text (prompt excluded)")
    prompt_length: int = Field(..., description="Input token count")
    output_length: int = Field(..., description="Output token count")
    ttft_ms: float = Field(..., description="Time to first token (ms)")
    latency_ms: float = Field(..., description="Total generation latency (ms)")
    tokens_per_sec: float = Field(..., description="Output throughput")
    model_name: str
    success: bool
    error_message: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_name: str
    device: str
