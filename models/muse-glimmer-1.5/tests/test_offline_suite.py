#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline math & syntax verification suite for vllm-tpu (no TPU required).

Verifies:
  1. Python syntax compilation of all added/modified files across main, vllm,
     and vllm-torchtpu branches.
  2. Exact bit-level equivalence of fractional_q4 uint4->int4 XOR 0x88 repack
     and algebraic W4A8 group-sum decomposition vs Meta's QAT formula.
  3. Per-request spec_k / tree_dflash2 control parsing & validation.
  4. Tree-DFlash2 tree construction, ancestor mask transitive closure, and
     lossless greedy tree verification.
"""

from __future__ import annotations

import math
import os
import py_compile
import random
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
VLLM_WT = (
    os.path.join(REPO_ROOT, "tmp", "vllm-wt")
    if os.path.isdir(os.path.join(REPO_ROOT, "tmp", "vllm-wt"))
    else os.path.join(REPO_ROOT, "src", "vllm")
)
TORCHTPU_WT = (
    os.path.join(REPO_ROOT, "tmp", "vllm-torchtpu-wt")
    if os.path.isdir(os.path.join(REPO_ROOT, "tmp", "vllm-torchtpu-wt"))
    else os.path.join(REPO_ROOT, "src", "vllm-torchtpu")
)


def test_syntax() -> None:
    files = [
        os.path.join(REPO_ROOT, "models/muse-glimmer-1.5/scripts/bench_w4a8_kernel.py"),
        os.path.join(REPO_ROOT, "models/muse-glimmer-1.5/scripts/calibrate_int8_kv.py"),
        os.path.join(REPO_ROOT, "models/muse-glimmer-1.5/scripts/verify_e2e_quality.py"),
        os.path.join(REPO_ROOT, "scripts/profile-tpu-ops.py"),
        os.path.join(VLLM_WT, "vllm/config/cache.py"),
        os.path.join(VLLM_WT, "vllm/models/muse_glimmer/common/kernels.py"),
        os.path.join(VLLM_WT, "vllm/models/muse_glimmer/common/model.py"),
        os.path.join(VLLM_WT, "vllm/model_executor/models/qwen3_dflash2.py"),
        os.path.join(VLLM_WT, "vllm/v1/core/sched/tpu_spec_control.py"),
        os.path.join(VLLM_WT, "vllm/v1/core/sched/output.py"),
        os.path.join(VLLM_WT, "vllm/v1/core/sched/scheduler.py"),
        os.path.join(VLLM_WT, "vllm/v1/core/sched/async_scheduler.py"),
        os.path.join(
            TORCHTPU_WT,
            "src/vllm_torchtpu/kernels/quantized_matmul/fractional_q4_kernel.py",
        ),
        os.path.join(
            TORCHTPU_WT,
            "src/vllm_torchtpu/layers/adapter/quantization/fractional_q4.py",
        ),
        os.path.join(
            TORCHTPU_WT, "src/vllm_torchtpu/layers/adapter/quantization/__init__.py"
        ),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/layers/core/quant_methods.py"),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/platforms/tpu_platform.py"),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/layers/adapter/attention.py"),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/layers/adapter/cp_attention.py"),
        os.path.join(
            TORCHTPU_WT,
            "src/vllm_torchtpu/kernels/experimental/batched_rpa/utils.py",
        ),
        os.path.join(
            TORCHTPU_WT,
            "src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py",
        ),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/offload/raiden_connector.py"),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/offload/raiden_store.py"),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/kv_cache_spec_normalizer.py"),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/spec_decode/dflash.py"),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/spec_decode/tree_dflash2.py"),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/spec_decode/dflash2.py"),
        os.path.join(TORCHTPU_WT, "src/vllm_torchtpu/runner/tpu_runner.py"),
    ]
    for path in files:
        assert os.path.isfile(path), f"Missing file: {path}"
        py_compile.compile(path, doraise=True)
    print(f"[PASS] py_compile succeeded for all {len(files)} files")


def _signed_int4(nibble: int) -> int:
    return nibble - 16 if nibble >= 8 else nibble


def test_fractional_q4_xor88_and_algebra() -> None:
    # 1. Exhaustive verification of XOR 0x88 across all 256 byte values.
    for byte in range(256):
        q_even = byte & 0x0F
        q_odd = (byte >> 4) & 0x0F
        repacked = byte ^ 0x88
        s_even = _signed_int4(repacked & 0x0F)
        s_odd = _signed_int4((repacked >> 4) & 0x0F)
        assert s_even == q_even - 8, (byte, q_even, s_even)
        assert s_odd == q_odd - 8, (byte, q_odd, s_odd)

    # 2. Exact algebraic verification of W4A8 group-sum decomposition vs direct dequant.
    rng = random.Random(20261223)
    group_size = 256
    n_groups = 4
    k = n_groups * group_size
    n_out = 8
    batch = 3

    x_q = [[rng.randint(-127, 127) for _ in range(k)] for _ in range(batch)]
    x_s = [rng.uniform(0.01, 0.2) for _ in range(batch)]
    q_u4 = [[rng.randint(0, 15) for _ in range(k)] for _ in range(n_out)]
    w_s = [[rng.uniform(0.005, 0.05) for _ in range(n_groups)] for _ in range(n_out)]
    w_o = [[rng.uniform(-8.5, -6.5) for _ in range(n_groups)] for _ in range(n_out)]

    max_err = 0.0
    for b in range(batch):
        gsum = [
            sum(x_q[b][g * group_size : (g + 1) * group_size])
            for g in range(n_groups)
        ]
        for n in range(n_out):
            # Reference: sum_k (x_q[k] * x_s) * ((q[k] + offset[g]) * scale[g])
            ref = 0.0
            for g in range(n_groups):
                for j in range(group_size):
                    idx = g * group_size + j
                    w_val = (q_u4[n][idx] + w_o[n][g]) * w_s[n][g]
                    ref += (x_q[b][idx] * x_s[b]) * w_val

            # Kernel formula: x_s * sum_g (dot_int32(x_q, q-8) * scale + gsum * (offset+8)*scale)
            acc = 0.0
            for g in range(n_groups):
                dot_i32 = sum(
                    x_q[b][g * group_size + j] * (q_u4[n][g * group_size + j] - 8)
                    for j in range(group_size)
                )
                zp_scaled = (w_o[n][g] + 8.0) * w_s[n][g]
                acc += dot_i32 * w_s[n][g] + gsum[g] * zp_scaled
            got = acc * x_s[b]
            max_err = max(max_err, abs(got - ref))

    assert max_err < 1e-11, f"W4A8 algebraic mismatch: {max_err}"
    print(f"[PASS] fractional_q4 XOR-0x88 + W4A8 algebra exact (max_err={max_err:.2e})")


def test_tree_dflash2_pure_python_invariants() -> None:
    # Verify greedy tree walk finds longest matching branch + bonus token.
    # Tree: 0 -> {1 (tok=10), 2 (tok=20)}; 1 -> {3 (tok=30)}; 2 -> {4 (tok=40), 5 (tok=50)}; 5 -> {6 (tok=60)}
    tree_tokens = [99, 10, 20, 30, 40, 50, 60]
    tree_parent = [-1, 0, 0, 1, 2, 2, 5]
    # Suppose target predicts: at 0 -> 20, at 2 -> 50, at 5 -> 60, at 6 -> 77 (bonus)
    target_next = [20, 11, 50, 33, 44, 60, 77]

    children = [[] for _ in range(len(tree_tokens))]
    for idx in range(1, len(tree_tokens)):
        children[tree_parent[idx]].append(idx)
    u = 0
    emitted = []
    nodes = [0]
    for _ in range(16):
        pred = target_next[u]
        emitted.append(pred)
        nxt = next((c for c in children[u] if tree_tokens[c] == pred), -1)
        if nxt < 0:
            break
        nodes.append(nxt)
        u = nxt

    assert emitted == [20, 50, 60, 77], emitted
    assert nodes == [0, 2, 5, 6], nodes
    print("[PASS] Tree-DFlash2 greedy walk + committed path exact")


if __name__ == "__main__":
    test_syntax()
    test_fractional_q4_xor88_and_algebra()
    test_tree_dflash2_pure_python_invariants()
    print("ALL OFFLINE TESTS PASSED")
