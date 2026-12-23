#!/usr/bin/env bash
# Reproducible TPU v6e-1 standard benchmark for Muse Glimmer 1.5 W4A8:
#   - Cold prefill (c=1): 8K, 32K, 64K, 128K (with INT8/BF16 MFU%)
#   - Single-stream no-spec baseline (spec_k=0): prose c=1
#   - Linear DFlash2 (spec_k=15, tree_dflash2=false): prose/code/counting c=1..32
#   - Tree-DFlash2 (tree_dflash2=true, tree_size=32): prose/code/counting c=1..8
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_JS="${SCRIPT_DIR}/benchmark-vllm.mjs"

BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000}"
MODEL="${VLLM_MODEL:-}"
PREFILL_LENGTHS="${PREFILL_LENGTHS:-8192 32768 65536 131072}"
DECODE_CONCURRENCIES="${DECODE_CONCURRENCIES:-1,2,4,8,16,32}"
DECODE_MAX_TOKENS="${DECODE_MAX_TOKENS:-500}"
OUTPUT_FILE="${OUTPUT_FILE:-benchmark-results.jsonl}"

if [[ -z "${VLLM_API_KEY:-}" ]]; then
  echo "Error: VLLM_API_KEY must be set." >&2
  exit 1
fi

COMMON_ARGS=(--base-url "${BASE_URL}" --output "${OUTPUT_FILE}")
if [[ -n "${MODEL}" ]]; then
  COMMON_ARGS+=(--model "${MODEL}")
fi

echo "=== Muse Glimmer 1.5 W4A8 TPU v6e-1 Standard Benchmark ==="
echo "  base_url: ${BASE_URL}"
echo "  output:   ${OUTPUT_FILE}"

echo ">>> [1/4] Cold Prefill (${PREFILL_LENGTHS})"
for LEN in ${PREFILL_LENGTHS}; do
  node "${BENCH_JS}" --mode prefill --input-tokens "${LEN}" --concurrency 1 "${COMMON_ARGS[@]}"
done

echo ">>> [2/4] Single-stream No-Spec Baseline (spec_k=0, c=1)"
node "${BENCH_JS}" --mode prose --spec-k 0 --max-tokens "${DECODE_MAX_TOKENS}" --concurrency 1 "${COMMON_ARGS[@]}"

echo ">>> [3/4] Linear DFlash2 (spec_k=15, tree_dflash2=false, c=${DECODE_CONCURRENCIES})"
for MODE in prose code counting; do
  node "${BENCH_JS}" --mode "${MODE}" --spec-k 15 --tree-dflash2 false \
    --max-tokens "${DECODE_MAX_TOKENS}" --concurrency "${DECODE_CONCURRENCIES}" "${COMMON_ARGS[@]}"
done

echo ">>> [4/4] Tree-DFlash2 (tree_dflash2=true, tree_size=32, c=1,2,4,8)"
for MODE in prose code counting; do
  node "${BENCH_JS}" --mode "${MODE}" --tree-dflash2 true --tree-size 32 \
    --max-tokens "${DECODE_MAX_TOKENS}" --concurrency 1,2,4,8 "${COMMON_ARGS[@]}"
done
