#!/usr/bin/env bash
# Run the baseline KV-cache comparison on TinyLlama and generate a plot.
# This is the first-milestone benchmark script.
#
# Usage:
#   bash scripts/run_baseline.sh [MODEL_KEY]
#
# MODEL_KEY defaults to "tinyllama".

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$REPO_ROOT"

MODEL_KEY="${1:-tinyllama}"

echo "========================================"
echo "  llm-serving-bench  |  baseline run"
echo "  Model key : $MODEL_KEY"
echo "========================================"
echo ""

# Ensure output directories exist
mkdir -p data/results/plots

# Run KV-cache experiment (short / medium / long prompts, cache on/off)
python -m src.experiments.kv_cache \
    --model-config configs/model_configs.yaml \
    --model-key "$MODEL_KEY" \
    --prompt-config configs/prompts.yaml \
    --max-new-tokens 128 \
    --output data/results/baseline.csv \
    --plot

echo ""
echo "========================================"
echo "  Done!"
echo "  CSV  : data/results/baseline.csv"
echo "  CSV  : data/results/baseline_summary.csv"
echo "  Plot : data/results/plots/kv_cache_latency.png"
echo "========================================"
