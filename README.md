# llm-serving-bench

A reproducible benchmark and optimization lab for LLM serving.

Measures and compares:
- **TTFT** — time to first token
- **End-to-end latency** — total generation time
- **Tokens/sec** — output throughput
- **Requests/sec** — serving throughput
- **Peak memory** — GPU/CPU memory footprint

---

## Project layout

```
llm-serving-bench/
  configs/                  # YAML experiment configuration
    model_configs.yaml
    benchmark_matrix.yaml
    prompts.yaml
  src/
    common/                 # Shared utilities
      metrics.py            # MetricsCollector, BenchmarkResult schema
      utils.py              # Config loading, device helpers
      logging.py            # Structured CSV / parquet writer
    models/                 # Runner abstractions
      hf_runner.py          # HuggingFace baseline
      hf_quantized_runner.py# 8-bit / 4-bit via bitsandbytes
      vllm_runner.py        # Optional vLLM backend
    benchmarks/
      run_single.py         # Single-run CLI entry point
      run_matrix.py         # Sweep over benchmark_matrix.yaml
      prompts.py            # Prompt loader
    experiments/
      kv_cache.py           # KV-cache on/off comparison
      batching.py           # Batch-size sweep
      quantization.py       # Quantization comparison
      long_context.py       # Prompt-length scaling
    serving/
      api.py                # FastAPI inference server
      schemas.py            # Pydantic request/response models
  data/
    prompts/                # Raw prompt files
    results/                # CSV / parquet output, plots
  scripts/
    run_baseline.sh
    run_kv_cache.sh
    run_quant.sh
  tests/
    test_metrics.py
    test_prompt_loader.py
```

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Install vLLM — needs a matching CUDA build
#    See https://docs.vllm.ai/en/latest/getting_started/installation.html
```

---

## Quick start — first benchmark

```bash
# Run the baseline KV-cache comparison on a small model
bash scripts/run_baseline.sh

# Or invoke the experiment directly:
python -m src.experiments.kv_cache \
    --model configs/model_configs.yaml \
    --model-key tinyllama \
    --output data/results/baseline.csv
```

After the run you'll find:
- `data/results/baseline.csv` — raw metrics
- `data/results/plots/latency_vs_prompt_length.png` — latency plot

---

## Running individual benchmarks

### Single request
```bash
python -m src.benchmarks.run_single \
    --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --prompt "Explain transformers in one paragraph." \
    --max-new-tokens 128
```

### Full matrix sweep
```bash
python -m src.benchmarks.run_matrix \
    --config configs/benchmark_matrix.yaml \
    --output data/results/matrix.csv
```

### Quantization comparison
```bash
bash scripts/run_quant.sh
```

---

## FastAPI serving

```bash
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

# POST a generation request
curl -X POST http://localhost:8000/generate \
     -H "Content-Type: application/json" \
     -d '{"prompt": "Hello world", "max_new_tokens": 64}'
```

---

## Running tests

```bash
pytest tests/ -v
```

---

## Metrics schema

Each benchmark row saved to CSV:

| Field | Type | Description |
|---|---|---|
| timestamp | str (ISO-8601) | Wall-clock time of the run |
| runner_type | str | `hf`, `hf_quantized`, `vllm` |
| model_name | str | HuggingFace model ID |
| quantization | str | `none`, `int8`, `int4` |
| use_cache | bool | KV-cache enabled |
| batch_size | int | Number of sequences per batch |
| prompt_length | int | Input token count |
| max_new_tokens | int | Generation budget |
| ttft_ms | float | Time to first token (ms) |
| latency_ms | float | Total generation latency (ms) |
| tokens_per_sec | float | Output tokens per second |
| peak_memory_mb | float | Peak GPU/CPU memory (MB) |
| success | bool | Whether the run completed |
| error_message | str | Error description if `success=False` |

---

## Configuration

Edit `configs/model_configs.yaml` to add models, and `configs/benchmark_matrix.yaml`
to define sweep dimensions (batch sizes, quantization levels, prompt lengths).
