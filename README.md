# LLM Serving Benchmark Lab
> **TL;DR**
> - KV cache is not always beneficial — only improves latency for long prompts  
> - Batching is the highest-leverage optimization (~4–5× throughput gain)  
> - Combining KV cache + batching yields the best performance for long-context inference

Reproducible LLM inference benchmarking lab for analyzing KV cache, batching, and system-level performance tradeoffs.

**Demonstrates:**
- Reproducible benchmarking with warmup + repeated-run aggregation
- KV cache vs no-cache performance across prompt lengths
- Batch-size throughput scaling and interaction with caching
- Modular runner abstraction (HuggingFace baseline, vLLM-ready)
- Automatic plot generation from aggregated summary CSVs

---

## 🔥 Key Findings

- **KV cache hurts short prompts, helps long ones.** For sequences under ~60 tokens, cache overhead outweighs reuse gains. Benefit becomes measurable around 150+ tokens and grows with length.
- **Batching is the highest-leverage optimization.** Increasing batch size from 1 → 4 yields ~3.5–5× throughput improvement across all prompt lengths — more than any single caching or quantization change.
- **KV cache + batching compound.** For long prompts (150 tokens), the combination achieves ~255 tok/s vs ~157 tok/s for batching alone with no cache — a 60% additional gain.
- **TTFT is slightly higher with caching enabled.** Memory allocation and state initialization add measurable first-token overhead, even when cache improves total latency.
- **Single-run numbers are unreliable.** Warmup effects inflate cold-run latency significantly; conclusions should always come from repeated measured runs.

---

## 📊 Benchmark Results

### KV Cache vs Prompt Length
All results below are derived from aggregated summary statistics (5 runs per configuration, after warmup).

![KV Cache Latency](data/results/matrix/tinyllama-1.1b-chat-v1.0/plots/kv_cache_latency.png)

- At short prompts, `use_cache=False` is faster — cache setup cost dominates.
- The crossover point is around 100–150 tokens; beyond that, caching consistently wins.
- Shaded bands show run-to-run variance across 5 measured iterations — longer sequences exhibit higher variance, likely from GPU memory pressure.

### Throughput vs Batch Size
All results below are derived from aggregated summary statistics (5 runs per configuration, after warmup).

![Throughput vs Batch Size](data/results/matrix/tinyllama-1.1b-chat-v1.0/plots/throughput_vs_batch.png)

- Throughput scales approximately linearly from batch size 1 → 4, indicating underutilized compute at small batch sizes.
- KV cache provides an additional throughput boost at every batch size for long-context workloads.
- The gap between cache=True and cache=False widens with larger batches, suggesting cache reuse benefits compound with parallelism.

> These results establish a baseline for small models (TinyLlama).  
> Larger models (e.g., Mistral-7B) are expected to show stronger KV-cache benefits due to higher compute per token.

---

## 🧠 System Design

### Architecture

```mermaid
flowchart LR
    A[Prompt Suite / Request] --> B[Runner]
    B --> C[Executor<br/>warmup + measured runs]
    C --> D[Aggregation<br/>summary CSV]
    D --> E[Plots / Analysis]
```

### Project Structure

```
configs/                   YAML-driven model registry and sweep dimensions
src/
  common/
    metrics.py             BenchmarkResult dataclass — flat schema for every run
    aggregation.py         mean / median / min / max per config group
    logging.py             CSV / Parquet append with summary writer
    utils.py               model_slug(), device helpers, seed management
  models/
    hf_runner.py           HuggingFace baseline — streaming TTFT, CUDA sync
    hf_quantized_runner.py INT8 / INT4 via bitsandbytes
    vllm_runner.py         vLLM offline engine (plug-in ready)
  benchmarks/
    executor.py            run_with_warmup() — single reusable warmup helper
    run_single.py          CLI: one config, warmup + N measured runs
    run_matrix.py          CLI: cartesian sweep from benchmark_matrix.yaml
  experiments/
    kv_cache.py            cache on/off × 3 prompt lengths
    batching.py            batch-size sweep
    quantization.py        none / int8 / int4 comparison
  analysis/
    plot_results.py        shared plotting — KV-cache, throughput, latency profile
  serving/
    api.py                 FastAPI inference endpoint with metrics in response
data/results/
  baseline/<model>/        kv_cache experiment outputs
  single/<model>/          run_single outputs
  matrix/<model>/          run_matrix sweep outputs
```

Design principles:
- **Runner abstraction** — all runners share the same `.run()` interface and return `BenchmarkResult`; swapping backends requires no changes upstream.
- **Executor separation** — warmup logic lives in one place (`executor.py`), not duplicated across entry points.
- **Aggregation before plotting** — plots always read from `*_summary.csv`, never from raw per-run rows.
- **Auto-derived paths** — output paths are computed from `model_slug(model_name)`, keeping results organized without manual configuration.


---

## ⚙️ Benchmarking Methodology

| Practice | Why it matters |
|---|---|
| **Warmup runs (default: 2)** | First invocations incur JIT compilation, CUDA kernel launch overhead, and OS page faults. Discarding them prevents inflated cold-start numbers. |
| **Repeated measured runs (default: 5)** | GPU scheduling and memory pressure introduce timing noise. Aggregating across runs gives stable mean/median estimates. |
| **CUDA synchronize before/after** | `torch.cuda.synchronize()` ensures all kernels complete before the clock stops, preventing async GPU work from being excluded from latency. |
| **`torch.no_grad()` in worker thread** | Generation runs in a background thread for streaming TTFT; `no_grad` is thread-local and must be set inside the thread. |
| **Token count from streamer** | Output token count is taken from streamed chunks, not by re-tokenizing joined text — which can give different counts due to subword boundary effects. |
| **Summary CSV separate from raw** | Raw CSV preserves every run (useful for variance analysis); summary CSV aggregates per config for plotting and comparison. |

**Metrics collected per run:**

| Metric | Definition |
|---|---|
| `ttft_ms` | Wall-clock time from generation start to first output token |
| `latency_ms` | Total generation time (prompt → last token) |
| `tokens_per_sec` | Output tokens ÷ latency in seconds |
| `peak_memory_mb` | Peak GPU allocated memory during generation |

---

## 🚀 Quick Start

```bash
# Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Baseline KV-cache experiment
```bash
bash scripts/run_baseline.sh
```

### Single benchmark (custom prompt)
```bash
python -m src.benchmarks.run_single \
    --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --prompt "Explain transformers in one paragraph." \
    --warmup-runs 2 --runs 5
```

### Full matrix sweep
```bash
python -m src.benchmarks.run_matrix \
    --config configs/benchmark_matrix.yaml \
    --warmup-runs 2 --runs 5
```

### Regenerate plots from existing summary
```bash
python -m src.analysis.plot_results \
    --input data/results/matrix/tinyllama-1.1b-chat-v1.0/matrix_summary.csv
```

---

## 📁 Output Structure

Every command automatically writes three artifacts:

```
data/results/
  baseline/<model_slug>/
    baseline.csv              # raw — one row per measured run
    baseline_summary.csv      # aggregated — mean/median/min/max per config
    plots/
      kv_cache_latency.png

  single/<model_slug>/
    single.csv
    single_summary.csv
    plots/
      latency_profile.png

  matrix/<model_slug>/
    matrix.csv
    matrix_summary.csv
    plots/
      kv_cache_latency.png
      throughput_vs_batch.png
```

`model_slug` is derived automatically from the HuggingFace model name  
(e.g. `TinyLlama/TinyLlama-1.1B-Chat-v1.0` → `tinyllama-1.1b-chat-v1.0`).

---

## 🛠️ Configuration

**Add a model** — edit [`configs/model_configs.yaml`](configs/model_configs.yaml):
```yaml
my_model:
  model_name: "org/model-id"
  dtype: "bfloat16"
  device_map: "auto"
```

**Define a sweep** — edit [`configs/benchmark_matrix.yaml`](configs/benchmark_matrix.yaml):
```yaml
model_keys: [my_model]
batch_sizes: [1, 4, 8]
use_cache_values: [true, false]
warmup_runs: 2
timed_runs: 5
```

---

## 🚀 Future Work

- **Larger models** — Mistral 7B, LLaMA 3 8B inference profiles
- **Quantization sweep** — INT8 vs INT4 latency/quality tradeoff at scale
- **Long-context benchmarking** — prompt lengths up to 4096+ tokens
- **vLLM comparison** — continuous batching vs HF generate() at matched throughput
- **p95 / p99 latency** — tail latency metrics for serving SLO analysis
- **Speculative decoding** — draft model acceleration on long outputs
- **Distributed serving** — multi-GPU tensor parallel benchmarking

---

## Metrics Schema

Full raw CSV schema — one row per measured run:

| Field | Type | Description |
|---|---|---|
| `timestamp` | ISO-8601 str | Wall-clock time of the run |
| `runner_type` | str | `hf`, `hf_quantized`, `vllm` |
| `model_name` | str | HuggingFace model ID |
| `quantization` | str | `none`, `int8`, `int4` |
| `use_cache` | bool | KV-cache enabled |
| `batch_size` | int | Sequences per batch |
| `prompt_length` | int | Input token count |
| `max_new_tokens` | int | Generation budget |
| `ttft_ms` | float | Time to first token (ms) |
| `latency_ms` | float | Total generation latency (ms) |
| `tokens_per_sec` | float | Output tokens / second |
| `peak_memory_mb` | float | Peak GPU/CPU memory (MB) |
| `success` | bool | Whether the run completed |
| `error_message` | str | Error detail if `success=False` |

Summary CSV adds: `num_runs`, `success_rate`, and `{metric}_{mean,median,min,max}` for each numeric field.
