#!/usr/bin/env bash
# Sync local vllm-tpu repo + modified files from vllm and vllm-torchtpu worktrees
# onto a running Google Colab TPU session via `colab ssh`.
set -euo pipefail

SESSION="${COLAB_SESSION:-v6e-dev}"
REMOTE_ROOT="${REMOTE_ROOT:-/content/vllm-tpu}"
UVX_BIN="${UVX_BIN:-/nix/store/bx4rkvpf3g4wcnr9dzk9fkxp9ajw8dv3-uv-0.13.10/bin/uvx}"
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_TAR="$(mktemp /tmp/vllm-tpu-sync-XXXXXX.tar.gz)"
trap 'rm -f "$TMP_TAR"' EXIT

colab_ssh() {
  "$UVX_BIN" --from google-colab-cli colab --auth=oauth2 ssh -s "$SESSION" -- "$@"
}

echo "=== Packaging local vllm-tpu main + worktree patches ==="
STAGE_DIR="$(mktemp -d /tmp/vllm-tpu-stage-XXXXXX)"
trap 'rm -rf "$STAGE_DIR" "$TMP_TAR"' EXIT

mkdir -p "$STAGE_DIR/main" "$STAGE_DIR/patches"

# Package main workspace scripts/models/manifests (excluding tmp/ and .git/)
tar -C "$REPO_ROOT" \
  --exclude='.git' \
  --exclude='tmp' \
  --exclude='__pycache__' \
  --exclude='.venv' \
  -cf - . | tar -C "$STAGE_DIR/main" -xf -

# Export git patches + untracked files for vllm and vllm-torchtpu worktrees
for wt_name in vllm vllm-torchtpu; do
  wt_dir="$REPO_ROOT/tmp/${wt_name}-wt"
  if [[ -d "$wt_dir" ]]; then
    mkdir -p "$STAGE_DIR/patches/$wt_name"
    # Modified tracked files + untracked files -> overlay tarball
    (
      cd "$wt_dir"
      base_ref="$(git rev-list --max-parents=0 HEAD | tail -n 1)"
      {
        git diff --name-only "$base_ref"
        git ls-files --others --exclude-standard
      } | sort -u | grep -v '^$' > "$STAGE_DIR/patches/${wt_name}.files" || true
      if [[ -s "$STAGE_DIR/patches/${wt_name}.files" ]]; then
        tar -T "$STAGE_DIR/patches/${wt_name}.files" -cf - | tar -C "$STAGE_DIR/patches/$wt_name" -xf -
      fi
    )
  fi
done

tar -C "$STAGE_DIR" -czf "$TMP_TAR" .
SIZE_KB="$(du -k "$TMP_TAR" | awk '{print $1}')"
echo "Bundle size: ${SIZE_KB} KB -> syncing to session '${SESSION}:${REMOTE_ROOT}'"

colab_ssh "mkdir -p '${REMOTE_ROOT}'"
base64 "$TMP_TAR" | colab_ssh "base64 -d > /tmp/vllm-tpu-sync.tar.gz && \
  mkdir -p /tmp/vllm-tpu-unpack && \
  tar -xzf /tmp/vllm-tpu-sync.tar.gz -C /tmp/vllm-tpu-unpack && \
  cp -a /tmp/vllm-tpu-unpack/main/. '${REMOTE_ROOT}/' && \
  mkdir -p '${REMOTE_ROOT}/patches' && \
  cp -a /tmp/vllm-tpu-unpack/patches/. '${REMOTE_ROOT}/patches/' && \
  if [ -d '${REMOTE_ROOT}/src/vllm' ] && [ -d /tmp/vllm-tpu-unpack/patches/vllm ]; then \
    cp -a /tmp/vllm-tpu-unpack/patches/vllm/. '${REMOTE_ROOT}/src/vllm/'; \
  fi && \
  if [ -d '${REMOTE_ROOT}/src/vllm-torchtpu' ] && [ -d /tmp/vllm-tpu-unpack/patches/vllm-torchtpu ]; then \
    cp -a /tmp/vllm-tpu-unpack/patches/vllm-torchtpu/. '${REMOTE_ROOT}/src/vllm-torchtpu/'; \
  fi && \
  rm -rf /tmp/vllm-tpu-unpack /tmp/vllm-tpu-sync.tar.gz && \
  echo 'Synced cleanly to ${REMOTE_ROOT}'"
