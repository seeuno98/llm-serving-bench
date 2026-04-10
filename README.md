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

> **Note:** First-run latency can be inflated by JIT compilation, GPU cache
> warming, and OS-level memory effects.  Always use repeated measured runs
> and discard warmup iterations — do not draw conclusions from a single cold
> execution.

```bash
# Run the baseline KV-cache comparison (2 warmup + 5 measured runs per config)
bash scripts/run_baseline.sh

# Or invoke the experiment directly with explicit warmup and run counts:
python -m src.experiments.kv_cache \
    --model-key tinyllama \
    --warmup-runs 2 \
    --runs 5 \
    --output data/results/baseline.csv
```

After the run you'll find:
- `data/results/baseline.csv` — raw per-run metrics (all measured iterations)
- `data/results/baseline_summary.csv` — aggregated stats (mean/median/min/max per config)
- `data/results/plots/kv_cache_latency.png` — latency plot (drawn from summary means)

---

## Running individual benchmarks

### Single benchmark (with warmup + repeated runs)
```bash
python -m src.benchmarks.run_single \
    --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --prompt "Explain transformers in one paragraph." \
    --max-new-tokens 128 \
    --warmup-runs 2 \
    --runs 5 \
    --output data/results/single.csv
```

### Full matrix sweep
```bash
python -m src.benchmarks.run_matrix \
    --config configs/benchmark_matrix.yaml \
    --warmup-runs 2 \
    --runs 5 \
    --output data/results/matrix.csv
```
This produces both `matrix.csv` (raw) and `matrix_summary.csv` (aggregated).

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

## KV Cache Benchmark Findings

We evaluated the impact of KV caching on inference performance across different prompt lengths using TinyLlama (1.1B).

### Key observations
* **Short prompts (≤ 6 tokens)**

  KV cache degrades performance:

  * latency increased from ~185 ms → ~242 ms
  * throughput decreased from ~72 → ~54 tokens/sec

* **Medium prompts (~60 tokens)**

  KV cache still shows slight overhead with minimal benefit.

* **Longer prompts (~150 tokens)**

  KV cache becomes beneficial:
  * latency reduced from ~2545 ms → ~2303 ms
  * throughput improved from ~50 → ~58 tokens/sec
  
### Insight

KV cache introduces overhead (memory allocation, bookkeeping) and is not universally beneficial.
It provides measurable gains only once sequence length is sufficiently large to amortize that overhead.

### Additional observations
* **Time-to-first-token (TTFT)** is slightly higher with caching, indicating initialization cost.
* **Variance increases for longer sequences**, likely due to GPU memory pressure and kernel scheduling effects.


## Batching Findings

### Batching impact

Increasing batch size from 1 → 4 significantly improves throughput:

- Short prompts:
  - ~70 → ~250 tokens/sec (~3.5x increase)

- Long prompts:
  - ~50 → ~255 tokens/sec (~5x increase)

Batching amortizes model compute across multiple requests, making it one of the most effective strategies for improving inference throughput.

### Interaction with KV cache

For long prompts (150 tokens):

- KV cache + batching achieved the highest throughput (~255 tokens/sec)
- No-cache + batching was significantly slower (~157 tokens/sec)

This suggests that:
- batching improves overall utilization
- KV cache improves per-sequence efficiency
- combining both yields the best performance for long-context inference

## Configuration

Edit `configs/model_configs.yaml` to add models, and `configs/benchmark_matrix.yaml`
to define sweep dimensions (batch sizes, quantization levels, prompt lengths).
