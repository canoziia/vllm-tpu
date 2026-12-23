#!/usr/bin/env bash
# Setup script for Google Colab / Cloud TPU v6e-1 VM.
# Clones upstream vllm + vllm-torchtpu at the exact SHAs pinned in manifests/*.env,
# applies overlays synced from our `vllm` and `vllm-torchtpu` branches, installs
# TorchTPU + dependencies, and downloads Muse-Glimmer-1.5-30B-INT4 + assistant.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/content/vllm-tpu}"
VLLM_DIR="${VLLM_DIR:-${REPO_ROOT}/src/vllm}"
TORCHTPU_DIR="${TORCHTPU_DIR:-${REPO_ROOT}/src/vllm-torchtpu}"
MODEL_ROOT="${MODEL_ROOT:-/content/models}"
DOWNLOAD_MODELS="${DOWNLOAD_MODELS:-1}"

# Read pinned upstream refs from manifests
# shellcheck source=/dev/null
source "${REPO_ROOT}/manifests/vllm.env"
VLLM_UPSTREAM_URL="${SOURCE_REPO}"
VLLM_UPSTREAM_SHA="${SOURCE_COMMIT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/manifests/vllm-torchtpu.env"
TORCHTPU_UPSTREAM_URL="${TORCHTPU_SOURCE_REPO}"
TORCHTPU_UPSTREAM_SHA="${TORCHTPU_SOURCE_COMMIT}"

echo "=== [1/5] Inspecting TPU v6e-1 environment ==="
python3 --version
which uv || pip install -q uv
tpu-info 2>/dev/null || true

echo "=== [2/5] Preparing patched vllm & vllm-torchtpu source trees ==="
mkdir -p "${REPO_ROOT}/src"
if [[ ! -d "${VLLM_DIR}/.git" ]]; then
  git clone --filter=blob:none --no-checkout "${VLLM_UPSTREAM_URL}" "${VLLM_DIR}"
  git -C "${VLLM_DIR}" checkout "${VLLM_UPSTREAM_SHA}"
fi
if [[ ! -d "${TORCHTPU_DIR}/.git" ]]; then
  git clone --filter=blob:none --no-checkout "${TORCHTPU_UPSTREAM_URL}" "${TORCHTPU_DIR}"
  git -C "${TORCHTPU_DIR}" checkout "${TORCHTPU_UPSTREAM_SHA}"
fi

# Apply branch overlays synced by scripts/sync-to-colab.sh
if [[ -d "${REPO_ROOT}/patches/vllm" ]]; then
  cp -a "${REPO_ROOT}/patches/vllm/." "${VLLM_DIR}/"
  echo "Applied vllm branch overlay."
fi
if [[ -d "${REPO_ROOT}/patches/vllm-torchtpu" ]]; then
  cp -a "${REPO_ROOT}/patches/vllm-torchtpu/." "${TORCHTPU_DIR}/"
  echo "Applied vllm-torchtpu branch overlay."
fi

echo "=== [3/5] Installing torch, torch_tpu, jax, libtpu & vllm-torchtpu deps ==="
uv pip install --system --no-cache-dir \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.13.0" "torchvision==0.28.0" "torch_tpu==0.3.0" \
  "jax==0.12.0" "jaxlib==0.12.0" "libtpu==0.0.50" \
  "tpu-sync-torch==0.1.2.dev20261215081910" \
  "tokamax==0.0.19.dev20261210" \
  "transformers>=5.18.0" "numba==0.65.0" "sentencepiece<0.2.2" \
  "tpu-info" "portpicker" "pathwaysutils" "ray[default]==2.60.1" \
  "huggingface_hub[hf_transfer]" "safetensors"

echo "=== [4/5] Installing patched vLLM + vllm-torchtpu (editable) ==="
VLLM_TARGET_DEVICE=tpu uv pip install --system --no-build-isolation --no-deps -e "${VLLM_DIR}"
uv pip install --system --no-build-isolation --no-deps -e "${TORCHTPU_DIR}"

echo "=== [5/5] Checking TPU JAX + TorchTPU visibility ==="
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
