#!/usr/bin/env bash
# Dedicated KV-cache experiment script.
#
# Usage:
#   bash scripts/run_kv_cache.sh [MODEL_KEY] [MAX_NEW_TOKENS]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$REPO_ROOT"

MODEL_KEY="${1:-tinyllama}"
MAX_NEW_TOKENS="${2:-128}"

echo "Running KV-cache experiment: model=$MODEL_KEY  max_new_tokens=$MAX_NEW_TOKENS"

mkdir -p data/results/plots

python -m src.experiments.kv_cache \
    --model-config configs/model_configs.yaml \
    --model-key "$MODEL_KEY" \
    --prompt-config configs/prompts.yaml \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --output data/results/kv_cache.csv \
    --plot

echo ""
echo "Results: data/results/kv_cache.csv"
echo "Plot   : data/results/plots/kv_cache_latency.png"
