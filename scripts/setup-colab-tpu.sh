#!/usr/bin/env bash
# Setup script for Google Colab / Cloud TPU v6e-1 VM.
# Creates an isolated Python 3.12 venv at /content/venv (required by
# vllm-torchtpu / tpu-sync-torch), clones upstream vllm + vllm-torchtpu at
# manifests/*.env SHAs, overlays our branch patches, installs dependencies,
# and downloads Muse-Glimmer-1.5-30B-INT4 + -INT4-assistant.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/content/vllm-tpu}"
VENV_DIR="${VENV_DIR:-/content/venv}"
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

echo "=== [1/6] Creating Python 3.12 venv at ${VENV_DIR} ==="
which uv || pip install -q uv
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  uv venv --python 3.12 "${VENV_DIR}"
fi
PY="${VENV_DIR}/bin/python"
"${PY}" --version

echo "=== [2/6] Preparing patched vllm & vllm-torchtpu source trees ==="
git config --global --add safe.directory '*'
mkdir -p "${REPO_ROOT}/src"
if [[ ! -d "${VLLM_DIR}/.git" ]]; then
  git clone --filter=blob:none --no-checkout "${VLLM_UPSTREAM_URL}" "${VLLM_DIR}"
  git -C "${VLLM_DIR}" checkout "${VLLM_UPSTREAM_SHA}"
fi
if [[ ! -d "${TORCHTPU_DIR}/.git" ]]; then
  git clone --filter=blob:none --no-checkout "${TORCHTPU_UPSTREAM_URL}" "${TORCHTPU_DIR}"
  git -C "${TORCHTPU_DIR}" checkout "${TORCHTPU_UPSTREAM_SHA}"
fi

if [[ -d "${REPO_ROOT}/patches/vllm" ]]; then
  cp -a "${REPO_ROOT}/patches/vllm/." "${VLLM_DIR}/"
  echo "Applied vllm branch overlay."
fi
if [[ -d "${REPO_ROOT}/patches/vllm-torchtpu" ]]; then
  cp -a "${REPO_ROOT}/patches/vllm-torchtpu/." "${TORCHTPU_DIR}/"
  echo "Applied vllm-torchtpu branch overlay."
fi

echo "=== [3/6] Installing PyTorch CPU, TorchTPU, JAX, libtpu & build deps ==="
uv pip install --python "${PY}" --no-cache-dir \
  --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.13.0" "torchvision==0.28.0" "torchaudio==2.11.0"

uv pip install --python "${PY}" --no-cache-dir \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.13.0" "torchvision==0.28.0" "torch_tpu==0.3.0" \
  "jax==0.12.0" "jaxlib==0.12.0" "libtpu==0.0.50" \
  "tpu-sync-torch==0.1.2.dev20261215081910" \
  "tokamax==0.0.19.dev20261210" \
  "transformers>=5.18.0" "numba==0.65.0" "sentencepiece<0.2.2" \
  "tpu-info" "portpicker" "pathwaysutils" "ray[default]==2.60.1" "ray[data]==2.60.1" \
  "huggingface_hub[hf_transfer]" "safetensors" \
  "setuptools>=61.0.0" "setuptools_scm[toml]>=8.0" "setuptools-rust>=1.9.0" "wheel" "packaging>=24.2" \
  "cmake>=3.26.1" "jinja2>=3.1.6" "absl-py" "pytest"

echo "=== [4/6] Installing vLLM common deps & editable vllm + vllm-torchtpu ==="
uv pip install --python "${PY}" --no-cache-dir \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "${VLLM_DIR}/requirements/common.txt"

VLLM_TARGET_DEVICE=tpu uv pip install --python "${PY}" --no-build-isolation --no-deps -e "${VLLM_DIR}"
uv pip install --python "${PY}" --no-build-isolation --no-deps -e "${TORCHTPU_DIR}"

echo "=== [5/6] Checking TPU JAX + TorchTPU + vLLM plugin visibility ==="
"${PY}" - << 'PY'
import jax, torch, torch_tpu, vllm
from vllm.platforms import current_platform
print("JAX:", jax.__version__, "devices:", jax.devices())
print("Torch:", torch.__version__, "TorchTPU:", torch.tpu.is_available(), "count:", torch.tpu.device_count())
print("vLLM platform:", type(current_platform).__name__, "is_tpu:", current_platform.is_tpu())
PY

if [[ "${DOWNLOAD_MODELS}" == "1" ]]; then
  echo "=== [6/6] Downloading Muse-Glimmer-1.5-30B-INT4 & INT4-assistant ==="
  mkdir -p "${MODEL_ROOT}"
  HF_HUB_ENABLE_HF_TRANSFER=1 "${PY}" - << PY
from huggingface_hub import snapshot_download
snapshot_download("meta-models/Muse-Glimmer-1.5-30B-INT4", local_dir="${MODEL_ROOT}/Muse-Glimmer-1.5-30B-INT4")
snapshot_download("meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", local_dir="${MODEL_ROOT}/Muse-Glimmer-1.5-30B-INT4-assistant")
print("Download complete.")
PY
fi

echo "=== Setup complete ==="
