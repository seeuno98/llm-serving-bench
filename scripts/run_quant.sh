#!/usr/bin/env bash
# Quantization comparison: float16 vs int8 vs int4.
#
# Requires bitsandbytes and a CUDA GPU.
#
# Usage:
#   bash scripts/run_quant.sh [MODEL_KEY]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$REPO_ROOT"

MODEL_KEY="${1:-tinyllama}"

echo "Running quantization experiment: model=$MODEL_KEY"

mkdir -p data/results/plots

python -m src.experiments.quantization \
    --model-config configs/model_configs.yaml \
    --model-key "$MODEL_KEY" \
    --prompt-config configs/prompts.yaml \
    --max-new-tokens 128 \
    --output data/results/quantization.csv \
    --plot

echo ""
echo "Results: data/results/quantization.csv"
echo "Plot   : data/results/plots/quantization.png"
