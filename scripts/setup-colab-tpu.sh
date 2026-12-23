#!/usr/bin/env bash
# Setup script for Google Colab / Cloud TPU v6e-1 VM.
# Installs Python 3.12 dependencies, vllm (patched `vllm` branch),
# vllm-torchtpu (patched `vllm-torchtpu` branch), and optionally downloads
# meta-models/Muse-Glimmer-1.5-30B-INT4 + -INT4-assistant.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/content/vllm-tpu}"
VLLM_DIR="${VLLM_DIR:-${REPO_ROOT}/tmp/vllm-wt}"
TORCHTPU_DIR="${TORCHTPU_DIR:-${REPO_ROOT}/tmp/vllm-torchtpu-wt}"
MODEL_ROOT="${MODEL_ROOT:-/content/models}"
DOWNLOAD_MODELS="${DOWNLOAD_MODELS:-1}"

echo "=== [1/4] Inspecting TPU v6e-1 environment ==="
python3 --version
which uv || pip install -q uv
tpu-info 2>/dev/null || true

echo "=== [2/4] Installing torch, torch_tpu, jax, libtpu & vllm-torchtpu deps ==="
uv pip install --system --no-cache-dir \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.13.0" "torchvision==0.28.0" "torch_tpu==0.3.0" \
  "jax==0.12.0" "jaxlib==0.12.0" "libtpu==0.0.50" \
  "tpu-sync-torch==0.1.2.dev20261215081910" \
  "tokamax==0.0.19.dev20261210" \
  "transformers>=5.18.0" "numba==0.65.0" "sentencepiece<0.2.2" \
  "tpu-info" "portpicker" "pathwaysutils" "ray[default]==2.60.1" \
  "huggingface_hub[hf_transfer]" "safetensors"

echo "=== [3/4] Installing patched vLLM + vllm-torchtpu (editable) ==="
VLLM_TARGET_DEVICE=tpu uv pip install --system --no-build-isolation --no-deps -e "${VLLM_DIR}"
uv pip install --system --no-build-isolation --no-deps -e "${TORCHTPU_DIR}"

echo "=== [4/4] Checking TPU JAX + TorchTPU visibility ==="
python3 - << 'PY'
import jax, torch, torch_tpu
print("JAX devices:", jax.devices())
print("TorchTPU available:", torch.tpu.is_available(), "count:", torch.tpu.device_count())
PY

if [[ "${DOWNLOAD_MODELS}" == "1" ]]; then
  echo "=== Downloading Muse-Glimmer-1.5-30B-INT4 & INT4-assistant ==="
  mkdir -p "${MODEL_ROOT}"
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 - << PY
from huggingface_hub import snapshot_download
snapshot_download("meta-models/Muse-Glimmer-1.5-30B-INT4", local_dir="${MODEL_ROOT}/Muse-Glimmer-1.5-30B-INT4")
snapshot_download("meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", local_dir="${MODEL_ROOT}/Muse-Glimmer-1.5-30B-INT4-assistant")
print("Download complete.")
PY
fi

echo "=== Setup complete ==="
