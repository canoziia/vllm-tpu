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
if [[ ! -f "${VLLM_DIR}/pyproject.toml" ]]; then
  rm -rf "${VLLM_DIR}"
  mkdir -p "${VLLM_DIR}"
  curl -fsSL --retry 3 "${VLLM_UPSTREAM_URL%.git}/archive/${VLLM_UPSTREAM_SHA}.tar.gz" \
    | tar -xz --strip-components=1 -C "${VLLM_DIR}"
fi
if [[ ! -f "${TORCHTPU_DIR}/pyproject.toml" ]]; then
  rm -rf "${TORCHTPU_DIR}"
  mkdir -p "${TORCHTPU_DIR}"
  curl -fsSL --retry 3 "${TORCHTPU_UPSTREAM_URL%.git}/archive/${TORCHTPU_UPSTREAM_SHA}.tar.gz" \
    | tar -xz --strip-components=1 -C "${TORCHTPU_DIR}"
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

SETUPTOOLS_SCM_PRETEND_VERSION=0.19.0.dev0 VLLM_TARGET_DEVICE=tpu \
  uv pip install --python "${PY}" --no-build-isolation --no-deps -e "${VLLM_DIR}"
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0.dev0 \
  uv pip install --python "${PY}" --no-build-isolation --no-deps -e "${TORCHTPU_DIR}"

echo "=== [5/6] Checking TPU JAX + TorchTPU + vLLM plugin visibility ==="
if [[ -z "${VBAR_CONTROL_SERVICE_URL:-}" && -r /proc/1/environ ]]; then
  while IFS='=' read -r k v; do
    case "$k" in
      TPU_*|PJRT_*|VBAR_*|SLICE_BUILDER_*|XRT_*|LIBTPU_*)
        [[ -z "${!k:-}" ]] && export "${k}=${v}"
        ;;
    esac
  done < <(tr '\0' '\n' < /proc/1/environ)
fi
export PJRT_DEVICE="${PJRT_DEVICE:-TPU}"
export TPU_SKIP_MDS_QUERY="${TPU_SKIP_MDS_QUERY:-1}"
"${PY}" - << 'PY'
import jax, torch, torch_tpu, vllm
from vllm.platforms import current_platform
print("JAX:", jax.__version__, "devices:", jax.devices())
print("Torch:", torch.__version__, "Accelerator:", torch.accelerator.is_available(), "count:", torch.accelerator.device_count())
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
