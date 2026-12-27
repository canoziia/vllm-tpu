#!/usr/bin/env bash
# Launch Muse Glimmer 1.5 30B W4A8 (INT4/INT8) on Google TPU v6e-1 with:
#   - Fractional Q4 W4A8 Pallas TPU kernels
#   - On-demand CPU vision encoder offload (VLLM_TPU_OFFLOAD_VISION=1, +1.54 GiB HBM)
#   - Mixed-precision KV cache: 13 Global Asymmetric INT4 (3.45 KiB/tok) + 39 SWA-2048 BF16 (int4_swa_bf16)
#   - Adaptive W4A8 DFlash2 + runtime Tree-DFlash2 (K=15/7/3/1 up to c=64 under token budget=128, auto-off above c=64)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${SCRIPT_DIR}/.env"
  set +a
fi

MODEL_PATH="${MODEL_PATH:-/content/models/Muse-Glimmer-1.5-30B-INT4}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-/content/models/Muse-Glimmer-1.5-30B-INT4-assistant}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"
API_KEY="${VLLM_API_KEY:-tpu-local-key}"

KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-int4_swa_bf16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
ENABLE_DFLASH2="${ENABLE_DFLASH2:-1}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-31}"
# Adaptive W4A8 DFlash2 scales K(c) across c=1..64 under VLLM_TPU_SPEC_TOKEN_BUDGET=128
# (K=15 for c<=8, K=7 for c<=16, K=3 for c<=32, K=1 for c<=64) to keep every step
# below the TPU v6e compute knee (44-67 step/s!), and disables drafting above c=64
# for zero-regression 128-way decode (2.45M Global INT4 tokens + 600 SWA blocks at 512K!).
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
# Static KV budget in bytes (mirrors vllm-sm80's --kv-cache-memory). Pins exact
# group_num_blocks=[19165, 600] (2,453,120 Global INT4 tokens = 4.68x 512K +
# 600 SWA blocks = 4.32 GiB supporting 35 simultaneous full-window long contexts),
# skips profile_run, keeps XLA compile cache stable across restarts, and holds
# <=29.79 / 31.24 GiB HBM at idle/steady-state. Set to "" to fall back to
# GPU_MEMORY_UTILIZATION.
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-13314398618}"
STRUCTURED_OUTPUTS_CONFIG="${STRUCTURED_OUTPUTS_CONFIG:-{\"backend\":\"auto\",\"disable_any_whitespace\":false}}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
SSE_KEEP_ALIVE_INTERVAL="${VLLM_SSE_KEEP_ALIVE_INTERVAL:-15}"
LONG_PREFILL_TOKEN_THRESHOLD="${VLLM_LONG_PREFILL_TOKEN_THRESHOLD:-2048}"
LONG_PREFILL_ADAPTIVE="${VLLM_LONG_PREFILL_TOKEN_THRESHOLD_ADAPTIVE:-1}"
PER_REQUEST_SPEC_METRICS="${VLLM_PER_REQUEST_SPEC_DECODE_METRICS:-detailed}"
ENABLE_LMCACHE="${ENABLE_LMCACHE:-0}"
LMCACHE_HOST="${LMCACHE_HOST:-127.0.0.1}"
LMCACHE_PORT="${LMCACHE_PORT:-5556}"
LMCACHE_CHUNK_SIZE="${LMCACHE_CHUNK_SIZE:-1024}"
LMCACHE_STORE_INTERVAL="${VLLM_TPU_LMCACHE_STORE_INTERVAL:-8192}"
LMCACHE_LOAD_FAILURE_POLICY="${LMCACHE_LOAD_FAILURE_POLICY:-recompute}"

# NHD achieves exact 2.0x INT8 KV compression for num_kv_heads=2, head_dim=128
# (kv_packing=4 -> ceil(4/4)=1 vs bf16 kv_packing=2 -> ceil(4/2)=2) and works
# natively with tp=1 DFlash2 drafter + kv_update_only RPA v3 kernels.
# Colab SSH shells strip container PID-1 TPU env vars (crucially
# VBAR_CONTROL_SERVICE_URL=172.28.0.1:8353 and SLICE_BUILDER_WORKER_IPS).
# Inherit them automatically from /proc/1/environ if unset.
if [[ -z "${VBAR_CONTROL_SERVICE_URL:-}" && -r /proc/1/environ ]]; then
  while IFS='=' read -r k v; do
    case "$k" in
      TPU_*|PJRT_*|VBAR_*|SLICE_BUILDER_*|XRT_*|LIBTPU_*)
        if [[ -z "${!k:-}" ]]; then
          export "${k}=${v}"
        fi
        ;;
    esac
  done < <(tr '\0' '\n' < /proc/1/environ)
fi
export PJRT_DEVICE="${PJRT_DEVICE:-TPU}"
export TPU_SKIP_MDS_QUERY="${TPU_SKIP_MDS_QUERY:-1}"
export TPU_WORKER_HOSTNAMES="${TPU_WORKER_HOSTNAMES:-localhost}"
export TPU_WORKER_ID="${TPU_WORKER_ID:-0}"

# Preload tcmalloc if available to avoid glibc ptmalloc host-dispatch contention.
if [[ -z "${LD_PRELOAD:-}" && -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
fi

export VLLM_KV_CACHE_LAYOUT="${VLLM_KV_CACHE_LAYOUT:-NHD}"
export VLLM_TPU_OFFLOAD_VISION="${VLLM_TPU_OFFLOAD_VISION:-1}"
export VLLM_TPU_VISION_ON_CPU="${VLLM_TPU_VISION_ON_CPU:-1}"
export VLLM_TPU_ASYNC_CPU_VISION="${VLLM_TPU_ASYNC_CPU_VISION:-1}"
export VLLM_TPU_DECOUPLED_SWA_POOL="${VLLM_TPU_DECOUPLED_SWA_POOL:-1}"
export VLLM_TPU_SWA_POOL_BLOCKS="${VLLM_TPU_SWA_POOL_BLOCKS:-600}"
export VLLM_TPU_DRAFT_SWA_POOL_BLOCKS="${VLLM_TPU_DRAFT_SWA_POOL_BLOCKS:-208}"
export VLLM_TPU_FQ4_DRAFTER_W4A8="${VLLM_TPU_FQ4_DRAFTER_W4A8:-1}"
export VLLM_TPU_SPEC_TOKEN_BUDGET="${VLLM_TPU_SPEC_TOKEN_BUDGET:-128}"
# Optional explicit cutoff; defaults to automatic budget // 2 (=64 for budget=128).
export VLLM_TPU_SPEC_MAX_CONCURRENCY="${VLLM_TPU_SPEC_MAX_CONCURRENCY:-0}"
export VLLM_TPU_HYBRID_BATCHED_RPA="${VLLM_TPU_HYBRID_BATCHED_RPA:-1}"
export VLLM_TPU_BATCHED_RPA_DECODE_MAX_BKV_SZ="${VLLM_TPU_BATCHED_RPA_DECODE_MAX_BKV_SZ:-512}"
export VLLM_TPU_BATCHED_RPA_VERIFY_PREFILL_TUNING="${VLLM_TPU_BATCHED_RPA_VERIFY_PREFILL_TUNING:-1}"
export VLLM_TPU_FQ4_FUSED_SWIGLU="${VLLM_TPU_FQ4_FUSED_SWIGLU:-1}"
export VLLM_TPU_FQ4_FUSED_MLP_PREFILL="${VLLM_TPU_FQ4_FUSED_MLP_PREFILL:-0}"
export VLLM_TPU_TREE_DFLASH2="${VLLM_TPU_TREE_DFLASH2:-0}"
export VLLM_TPU_TREE_SIZE="${VLLM_TPU_TREE_SIZE:-32}"
export VLLM_TPU_INT8_KV_K_SCALE="${VLLM_TPU_INT8_KV_K_SCALE:-0.0625}"
export VLLM_TPU_INT8_KV_V_SCALE="${VLLM_TPU_INT8_KV_V_SCALE:-0.0625}"
export VLLM_TPU_LMCACHE_STORE_INTERVAL="${LMCACHE_STORE_INTERVAL}"
export VLLM_TPU_LMCACHE_ASYNC_STORE="${VLLM_TPU_LMCACHE_ASYNC_STORE:-1}"
export VLLM_TPU_LMCACHE_MAX_INFLIGHT_MB="${VLLM_TPU_LMCACHE_MAX_INFLIGHT_MB:-160}"
export VLLM_TPU_LMCACHE_D2H_YIELD_MS="${VLLM_TPU_LMCACHE_D2H_YIELD_MS:-25}"
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:-/content/tpu_compile_cache}"
mkdir -p "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}"
if [[ -z "${VLLM_TPU_INT8_KV_SCALES_PATH:-}" && -f "${SCRIPT_DIR}/int8_kv_scales.json" ]]; then
  export VLLM_TPU_INT8_KV_SCALES_PATH="${SCRIPT_DIR}/int8_kv_scales.json"
fi

VLLM_BIN="${VLLM_BIN:-$(if [[ -x /content/venv/bin/vllm ]]; then echo /content/venv/bin/vllm; else echo vllm; fi)}"

# Build compile_sizes dynamically up to MAX_NUM_BATCHED_TOKENS (e.g. 4096 or 8192).
COMPILE_SIZES_LIST=()
for sz in 8 16 32 64 128 256 512 1024 2048 4096 8192; do
  if (( sz <= MAX_NUM_BATCHED_TOKENS )); then
    COMPILE_SIZES_LIST+=("${sz}")
  fi
done
COMPILE_SIZES_CSV="$(IFS=,; echo "${COMPILE_SIZES_LIST[*]}")"

ARGS=(
  "${VLLM_BIN}" serve "${MODEL_PATH}"
  --served-model-name "meta-models/Muse-Glimmer-1.5-30B-INT4"
  --host "${HOST}"
  --port "${PORT}"
  --sse-keep-alive-interval "${SSE_KEEP_ALIVE_INTERVAL}"
  --api-key "${API_KEY}"
  --dtype bfloat16
  --tensor-parallel-size 1
  --kv-cache-dtype "${KV_CACHE_DTYPE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --compilation-config "{\"compile_sizes\":[${COMPILE_SIZES_CSV}]}"
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --enable-auto-tool-choice
  --tool-call-parser muse_glimmer
  --reasoning-parser muse_glimmer
)

if (( LONG_PREFILL_TOKEN_THRESHOLD > 0 )); then
  ARGS+=(--long-prefill-token-threshold "${LONG_PREFILL_TOKEN_THRESHOLD}")
  if [[ "${LONG_PREFILL_ADAPTIVE}" == "1" ]]; then
    ARGS+=(--long-prefill-token-threshold-adaptive)
  fi
fi

if [[ -n "${KV_CACHE_MEMORY_BYTES}" ]]; then
  ARGS+=(--kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES}")
fi

if [[ "${ENABLE_LMCACHE}" == "1" ]]; then
  ARGS+=(
    --prefix-cache-retention-interval "${LMCACHE_STORE_INTERVAL}"
    --kv-transfer-config "{\"kv_connector\":\"LMCacheMPConnector\",\"kv_connector_module_path\":\"lmcache.integration.vllm.lmcache_mp_connector\",\"kv_role\":\"kv_both\",\"kv_load_failure_policy\":\"${LMCACHE_LOAD_FAILURE_POLICY}\",\"kv_connector_extra_config\":{\"lmcache.mp.host\":\"${LMCACHE_HOST}\",\"lmcache.mp.port\":${LMCACHE_PORT},\"lmcache.mp.mp_transfer_mode\":\"engine_driven\"}}"
  )
fi

if [[ -n "${STRUCTURED_OUTPUTS_CONFIG}" ]]; then
  ARGS+=(--structured-outputs-config "${STRUCTURED_OUTPUTS_CONFIG}")
fi

if [[ "${LANGUAGE_MODEL_ONLY}" == "1" ]]; then
  ARGS+=(--language-model-only)
fi

if [[ "${ENABLE_DFLASH2}" == "1" ]]; then
  SPEC_JSON="{\"method\":\"dflash\",\"model\":\"${DRAFT_MODEL_PATH}\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS},\"draft_sample_method\":\"greedy\"}"
  ARGS+=(--speculative-config "${SPEC_JSON}")
  if [[ -n "${PER_REQUEST_SPEC_METRICS}" && "${PER_REQUEST_SPEC_METRICS}" != "none" ]]; then
    ARGS+=(--per-request-spec-decode-metrics "${PER_REQUEST_SPEC_METRICS}")
  fi
fi

if [[ -n "${PROFILER_DIR:-}" ]]; then
  mkdir -p "${PROFILER_DIR}"
  export VLLM_SERVER_DEV_MODE=1
  ARGS+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROFILER_DIR}\"}")
fi

echo "Launching vLLM TPU v6e-1:"
printf '  %q\n' "${ARGS[@]}"
exec "${ARGS[@]}"
