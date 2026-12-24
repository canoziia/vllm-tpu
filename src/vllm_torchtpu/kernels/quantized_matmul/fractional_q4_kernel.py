# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vllm-tpu contributors
"""Pallas TPU W4A8 / W4A16 matmul kernel for Meta Muse Glimmer 1.5 fractional_q4.

Weight format (fractional_q4, group_size=256):
  Checkpoint stores:
    - weight_packed: uint8 [N, K // 2], low nibble = even col, high nibble = odd col,
      unsigned uint4 code q in [0, 15].
    - weight_scale:  float16 [N, K // 256]
    - weight_offset: float16 [N, K // 256] (fractional zero-point)
  Exact dequantization:
    W[n, k] = (q[n, k] + weight_offset[n, k // 256]) * weight_scale[n, k // 256]

TPU v6e-1 (Trillium) K-major Split-Half INT8-Packed Layout:
  Shift unsigned q in [0, 15] to signed q_s = q - 8 in [-8, 7].
  For each group g in [0, G), G = K // 256, and each output column n in [0, N_pad):
    - Pack q_s[n, g, 0:128] into the low 4 bits (signed two's complement) and
      q_s[n, g, 128:256] into the high 4 bits (signed two's complement) of a
      single signed int8 byte -> w_pack: int8 [G, 128, N_pad].
    - Precompute 2D bfloat16 scales:
        w_scale[g, n]     = bf16(weight_scale[n, g])
        w_zp_scaled[g, n] = bf16((weight_offset[n, g] + 8.0) * weight_scale[n, g])

  Why this layout achieves 1,200–1,350+ GB/s on TPU v6e-1 with standard torch.int8:
    1. TorchTPU pallas.jax_op does not support jnp.int4 tensors directly, and runtime
       bitcast_convert_type(uint8/fp4 -> int4) breaks XLA MXU fusion (10x slower).
    2. Inside Pallas VMEM, each int8 weight tile [128, bn] is DMA-loaded ONCE from HBM
       at 4 bits/weight and unpacked in 2 VPU cycles via arithmetic shifts:
           w_lo = (w_p << 4) >> 4   # [128, bn] int8  (k in [0..127])
           w_hi =  w_p >> 4         # [128, bn] int8  (k in [128..255])
           w_256 = concat([w_lo, w_hi], axis=0)  # [256, bn] int8 -> FULL 256x256 MXU!
    3. Exact-divisor bn tiles (e.g. 4352 for qkvg, 3328 for o/down, 6656 for gate_up)
       eliminate runtime weight padding completely.
    4. Padding M < 8 -> 8 fills TPU's 8-sublane tile so single-stream decode (M=1)
       matches M=16 latency (~12 ms standalone, ~9 ms inside compiled 52L graph).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
    get_device_vmem_limit,
)
from vllm_torchtpu.kernels.quantized_matmul.util import next_multiple

GROUP_SIZE = 256
MXU_SIZE = 256


class FractionalQ4TunedConfig(NamedTuple):
    batch_block_size: int
    out_block_size: int
    groups_per_step: int


def _pick_groups_per_step(n_groups: int, max_groups: int = 13) -> int:
    """Pick largest divisor of n_groups <= max_groups (e.g. 13 for G=26/78/130, 8 for G=16)."""
    for g in range(min(n_groups, max_groups), 0, -1):
        if n_groups % g == 0:
            return g
    return 1


def _pick_exact_bn(n_out: int, target_bn: int, min_bn: int = 256) -> int:
    """Pick largest divisor of n_out that is a multiple of 128 and <= target_bn.

    Avoids runtime jnp.pad weight copies whenever n_out is divisible by a good
    128-aligned tile (true for every Muse Glimmer 1.5 linear & padded lm_head).
    """
    if n_out % 128 != 0:
        return min(target_bn, next_multiple(n_out, 128))
    # Search downward from min(n_out, target_bn) for exact 128-aligned divisor.
    upper = min(n_out, target_bn)
    upper = (upper // 128) * 128
    for cand in range(upper, min_bn - 1, -128):
        if n_out % cand == 0:
            return cand
    # Fallback: search slightly upward up to 2x target_bn for exact divisor (e.g. 6656 for gate_up).
    for cand in range(upper + 128, min(n_out, target_bn * 2) + 1, 128):
        if n_out % cand == 0:
            return cand
    return min(target_bn, next_multiple(n_out, 128))


def default_groups_per_step(n_groups: int) -> int:
    """Canonical groups_per_step matching load-time 3D scale pre-packing.

    Single-K-tile (`g_tiles == 1`) eliminates acc_ref scratchpad & reduction
    overhead completely for G=16 (o_proj) and G=26 (qkvg, gate_up, lm_head,
    DFlash2 drafter), while G=78 (down_proj) uses g_blk=13 (g_tiles=6).
    """
    if n_groups <= 26 and n_groups in (8, 16, 26):
        return n_groups
    return _pick_groups_per_step(n_groups, max_groups=13)


def select_tuned_config(
    n_batch: int,
    n_out: int,
    n_in: int,
    mode: str = "w4a8",
) -> FractionalQ4TunedConfig:
    """Select TPU v6e-1 tuned (bm, bn, g_blk) for decode and prefill regimes.

    Benchmarked on live TPU v6e-1:
      - Decode (M <= 32): single-K-tile (g_blk=26 for G=26, g_blk=16 for G=16)
        with zero-op pre-packed 3D scales and fused x_scale epilogue achieves
        1,340+ GB/s on gate_up and ~1,650 GB/s on qkvg with zero acc_ref overhead.
      - Prefill (M >= 512): bm=1024, bn=1664/2176, g_blk=26/16/13 with fused
        x_scale epilogue hits 569–625 TOPS (62–68% BF16 MFU per matmul).
    """
    del mode
    n_groups = n_in // GROUP_SIZE
    g_blk = default_groups_per_step(n_groups)

    if n_batch <= 32:
        bm = 8 if n_batch <= 8 else (16 if n_batch <= 16 else 32)
        if n_out == 39936:
            # gate_up: single-K-tile g_blk=26 with bn=3328 (1,340 GB/s, 102us)
            target_bn = 3328
        elif n_out == 8704:
            # qkvg: single-K-tile g_blk=26 with bn=2176 (or 4352 if g_blk=13)
            target_bn = 2176 if g_blk == 26 else 4352
        elif n_out == 6656:
            # down_proj (K=19968, g_blk=13) -> bn=6656; o_proj (K=4096, g_blk=16) -> bn=3328
            target_bn = 6656 if n_groups > 16 else 3328
        else:
            target_bn = 4096
    elif n_batch <= 64:
        bm = 64
        target_bn = 2176 if n_out == 8704 else (3328 if n_out in (6656, 39936) else 4096)
    elif n_batch <= 256:
        bm = min(256, next_multiple(n_batch, 64))
        target_bn = 3328 if n_out in (6656, 39936) else (2176 if n_out == 8704 else 2048)
    elif n_batch <= 512:
        bm = 512
        target_bn = 2176 if n_out == 8704 else (1664 if n_out in (6656, 39936) else 1024)
    else:
        bm = 1024 if n_batch >= 1024 else 512
        target_bn = 2176 if n_out == 8704 else (1664 if n_out in (6656, 39936) else 1024)

    bn = _pick_exact_bn(n_out, target_bn, min_bn=128)

    # Guard VMEM budget (96 MiB on TPU v6e): double-buffered weights [g_blk, 128, bn]
    # + double-buffered lhs [g_blk, bm, 256] + double-buffered out [bm, bn] bf16
    # + optional fp32 acc_ref [bm, bn] (only when g_tiles > 1) + unpacked [256, bn].
    max_vmem_target = min(68 * 1024 * 1024, int(get_device_vmem_limit() * 0.72))
    while True:
        g_tiles = n_groups // g_blk
        est_bytes = (
            bm * bn * 2 * 2  # double-buffered bf16 output
            + (bm * bn * 4 if g_tiles > 1 else 0)  # fp32 acc_ref only for multi-K
            + g_blk * 128 * bn * 2  # double-buffered w_pack int8
            + g_blk * bm * 256 * 2  # double-buffered lhs int8
            + 256 * bn * 2  # unpacked tile temporary
        )
        if est_bytes <= max_vmem_target:
            break
        if bm > 256:
            bm //= 2
        elif bn > 512 and (n_out % (bn // 2) == 0 or n_out < bn):
            bn //= 2
        elif g_blk > 1:
            g_blk = _pick_groups_per_step(n_groups, max_groups=g_blk - 1)
        else:
            break

    return FractionalQ4TunedConfig(
        batch_block_size=bm,
        out_block_size=bn,
        groups_per_step=g_blk,
    )


def pack_hf_uint4_to_i8_kmajor_jax(weight_packed_u8: jax.Array) -> jax.Array:
    """Convert HF fractional_q4 uint8 [N, K // 2] -> K-major split-half int8 [G, 128, N].

    Low nibble of each output byte stores signed q_s[g, 0:128], high nibble stores
    signed q_s[g, 128:256], where q_s = q - 8 in [-8, 7].
    """
    n_out, half_k = weight_packed_u8.shape
    k_in = half_k * 2
    n_groups = k_in // GROUP_SIZE
    q_even = (weight_packed_u8 & jnp.uint8(0x0F)).astype(jnp.int8) - jnp.int8(8)
    q_odd = (weight_packed_u8 >> jnp.uint8(4)).astype(jnp.int8) - jnp.int8(8)
    q_s = jnp.stack([q_even, q_odd], axis=-1).reshape(n_out, n_groups, GROUP_SIZE)
    lo = q_s[:, :, :128].astype(jnp.uint8) & jnp.uint8(0x0F)
    hi = (q_s[:, :, 128:].astype(jnp.uint8) & jnp.uint8(0x0F)) << jnp.uint8(4)
    packed = (lo | hi).astype(jnp.int8)  # [N, G, 128]
    return jnp.transpose(packed, (1, 2, 0))  # [G, 128, N]


def quantize_activations_w4a8(
    x: jax.Array,  # [M, K] bf16/fp32
    group_size: int = GROUP_SIZE,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Dynamic per-token symmetric INT8 quantization + per-group int8 row sums.

    Matches Meta Muse Glimmer 1.5 qat_quantization_spec.json:
      scale = fp16(max(amax / 127.0, 2^-24))
      x_q   = clip(rtne(x / scale), -127, 127)
    Returns:
      x_q:      int8  [M, G, 256]
      x_scale:  fp32  [M, 1]
      x_gsum:   fp32  [M, G]
    """
    m, k = x.shape
    n_groups = k // group_size
    x_f32 = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True)
    x_scale = (
        jnp.maximum(amax / 127.0, jnp.float32(2.0**-24))
        .astype(jnp.float16)
        .astype(jnp.float32)
    )
    x_q = (
        jnp.clip(jnp.rint(x_f32 / x_scale), -127.0, 127.0)
        .astype(jnp.int8)
        .reshape(m, n_groups, group_size)
    )
    x_gsum = jnp.sum(x_q.astype(jnp.int32), axis=-1).astype(jnp.float32)
    return x_q, x_scale, x_gsum


@jax.jit(static_argnames=["quantize_activation", "group_size"])
def fractional_q4_matmul_ref(
    x: jax.Array,  # [M, K] bf16
    w_pack: jax.Array,  # [G, 128, N] int8 (split-half packed signed int4)
    w_scale: jax.Array,  # [G, N] bf16/fp32
    w_zp_scaled: jax.Array,  # [G, N] bf16/fp32 = (offset + 8) * scale
    *,
    quantize_activation: bool = True,
    group_size: int = GROUP_SIZE,
) -> jax.Array:
    """Pure JAX FP32 reference implementing exact fractional_q4 W4A8 / W4A16 math."""
    n_groups, half_gs, n_out = w_pack.shape
    assert half_gs * 2 == group_size
    w_lo = ((w_pack << jnp.int8(4)) >> jnp.int8(4)).astype(jnp.float32)
    w_hi = (w_pack >> jnp.int8(4)).astype(jnp.float32)
    w_qs = jnp.concatenate([w_lo, w_hi], axis=1)  # [G, 256, N]
    w_deq = (
        w_qs * w_scale[:, None, :].astype(jnp.float32)
        + w_zp_scaled[:, None, :].astype(jnp.float32)
    ).reshape(n_groups * group_size, n_out)

    if quantize_activation:
        x_q, x_scale, _ = quantize_activations_w4a8(x, group_size=group_size)
        x_eff = x_q.reshape(x.shape[0], -1).astype(jnp.float32) * x_scale
    else:
        x_eff = x.astype(jnp.float32)

    out = jnp.matmul(x_eff, w_deq, preferred_element_type=jnp.float32)
    return out.astype(x.dtype)


def _prepare_scale_blocks(
    w_s: jax.Array,  # [G, N_pad] OR pre-packed [g_tiles, g_blk_pad, N_pad]
    g_tiles: int,
    g_blk: int,
    g_blk_pad: int,
    orig_g: int,
) -> jax.Array:
    """Return [g_tiles, g_blk_pad, N_pad] scales with zero-op fast path for pre-packed 3D."""
    if w_s.ndim == 3:
        if w_s.shape[0] == g_tiles and w_s.shape[1] == g_blk_pad:
            return w_s
        # Fallback if a different g_blk was requested: recover exact [orig_g, N].
        pre_tiles = w_s.shape[0]
        pre_g_blk = orig_g // pre_tiles
        w_s = w_s[:, :pre_g_blk, :].reshape(orig_g, w_s.shape[2])
    s = w_s.reshape(g_tiles, g_blk, w_s.shape[1])
    if g_blk_pad > g_blk:
        s = jnp.pad(s, ((0, 0), (0, g_blk_pad - g_blk), (0, 0)))
    return s


@jax.jit(
    static_argnames=[
        "group_size",
        "tuned_config",
    ]
)
def fractional_q4_matmul_w4a8(
    x: jax.Array,  # [M, K] bf16
    w_pack: jax.Array,  # [G, 128, N] int8
    w_scale: jax.Array,  # [G, N] OR pre-packed [g_tiles, g_blk_pad, N] bf16/fp32
    w_zp_scaled: jax.Array,  # [G, N] OR pre-packed [g_tiles, g_blk_pad, N] bf16/fp32
    *,
    group_size: int = GROUP_SIZE,
    tuned_config: FractionalQ4TunedConfig | None = None,
) -> jax.Array:
    """Pallas TPU W4A8 kernel using K-major split-half int8-packed weights,
    zero-op pre-packed 3D scales, single-K-tile fast path, and fused x_scale epilogue."""
    orig_m, orig_k = x.shape
    n_groups, half_gs, orig_n = w_pack.shape
    assert half_gs * 2 == group_size
    assert orig_k == n_groups * group_size, f"K mismatch: x={x.shape}, w_pack={w_pack.shape}"
    assert w_scale.shape[-1] == orig_n, w_scale.shape
    assert w_zp_scaled.shape[-1] == orig_n, w_zp_scaled.shape

    if tuned_config is None:
        tuned_config = select_tuned_config(orig_m, orig_n, orig_k, mode="w4a8")

    bm = tuned_config.batch_block_size
    bn = tuned_config.out_block_size
    g_blk = tuned_config.groups_per_step
    assert n_groups % g_blk == 0, f"G={n_groups} must divide g_blk={g_blk}"
    g_tiles = n_groups // g_blk
    g_blk_pad = next_multiple(g_blk, 8)

    padded_m = next_multiple(orig_m, bm)
    if padded_m > orig_m:
        x = jnp.pad(x, ((0, padded_m - orig_m), (0, 0)))

    padded_n = next_multiple(orig_n, bn)
    if padded_n > orig_n:
        pad_n = padded_n - orig_n
        w_pack = jnp.pad(w_pack, ((0, 0), (0, 0), (0, pad_n)))
        pad_spec = ((0, 0), (0, 0), (0, pad_n)) if w_scale.ndim == 3 else ((0, 0), (0, pad_n))
        w_scale = jnp.pad(w_scale, pad_spec)
        w_zp_scaled = jnp.pad(w_zp_scaled, pad_spec)

    x_q_flat, x_scale, x_gsum = quantize_activations_w4a8(x, group_size=group_size)
    x_q = jnp.transpose(x_q_flat, (1, 0, 2))  # [G, M, 256] int8
    x_gsum_blk = jnp.transpose(x_gsum.reshape(padded_m, g_tiles, g_blk), (1, 0, 2))
    gsum_stride = next_multiple(g_blk, 128)
    if gsum_stride > g_blk:
        x_gsum_blk = jnp.pad(x_gsum_blk, ((0, 0), (0, 0), (0, gsum_stride - g_blk)))
    # Broadcast per-token x_scale to [M, 128] so Pallas fuses output scaling inside
    # _store(), eliminating post-kernel [M, N] HBM roundtrips (~65ms on 8K prefill).
    x_scale_128 = jnp.broadcast_to(x_scale, (padded_m, 128))

    ws_3d = _prepare_scale_blocks(w_scale, g_tiles, g_blk, g_blk_pad, n_groups)
    wz_3d = _prepare_scale_blocks(w_zp_scaled, g_tiles, g_blk, g_blk_pad, n_groups)

    m_tiles = padded_m // bm
    n_tiles = padded_n // bn
    vmem_limit = min(get_device_vmem_limit(), 80 * 1024 * 1024)

    if g_tiles == 1:
        def kernel_body_single_k(xq_ref, xgs_ref, xs_ref, w_ref, ws_ref, wz_ref, out_ref):
            acc = jnp.zeros((bm, bn), dtype=jnp.float32)
            ws_blk = ws_ref[0].astype(jnp.float32)
            wz_blk = wz_ref[0].astype(jnp.float32)
            xgs_blk = xgs_ref[0]
            for i in range(g_blk):
                w_p = w_ref[i]
                w_lo = (w_p << jnp.int8(4)) >> jnp.int8(4)
                w_hi = w_p >> jnp.int8(4)
                w_256 = jnp.concatenate([w_lo, w_hi], axis=0)
                dot = jax.lax.dot_general(
                    xq_ref[i],
                    w_256,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.int32,
                ).astype(jnp.float32)
                acc = (
                    acc
                    + dot * ws_blk[i : i + 1, :]
                    + xgs_blk[:, i : i + 1] * wz_blk[i : i + 1, :]
                )
            out_ref[...] = (acc * xs_ref[:, :1]).astype(out_ref.dtype)

        pallas_fn = pl.pallas_call(
            kernel_body_single_k,
            out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(m_tiles, n_tiles),
                in_specs=[
                    pl.BlockSpec((g_blk, bm, group_size), lambda m_i, n_i: (0, m_i, 0)),
                    pl.BlockSpec((1, bm, gsum_stride), lambda m_i, n_i: (0, m_i, 0)),
                    pl.BlockSpec((bm, 128), lambda m_i, n_i: (m_i, 0)),
                    pl.BlockSpec((g_blk, half_gs, bn), lambda m_i, n_i: (0, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
                ],
                out_specs=pl.BlockSpec((bm, bn), lambda m_i, n_i: (m_i, n_i)),
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=vmem_limit,
            ),
        )
    else:
        def kernel_body(xq_ref, xgs_ref, xs_ref, w_ref, ws_ref, wz_ref, out_ref, acc_ref):
            gid = pl.program_id(2)

            @pl.when(gid == 0)
            def _zero_acc():
                acc_ref[...] = jnp.zeros_like(acc_ref)

            acc = acc_ref[...]
            ws_blk = ws_ref[0].astype(jnp.float32)  # [g_blk_pad, bn]
            wz_blk = wz_ref[0].astype(jnp.float32)
            xgs_blk = xgs_ref[0]  # [bm, gsum_stride]

            for i in range(g_blk):
                w_p = w_ref[i]  # [128, bn] int8
                w_lo = (w_p << jnp.int8(4)) >> jnp.int8(4)
                w_hi = w_p >> jnp.int8(4)
                w_256 = jnp.concatenate([w_lo, w_hi], axis=0)  # [256, bn] int8
                dot = jax.lax.dot_general(
                    xq_ref[i],
                    w_256,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.int32,
                ).astype(jnp.float32)
                acc = (
                    acc
                    + dot * ws_blk[i : i + 1, :]
                    + xgs_blk[:, i : i + 1] * wz_blk[i : i + 1, :]
                )

            acc_ref[...] = acc

            @pl.when(gid == g_tiles - 1)
            def _store():
                out_ref[...] = (acc * xs_ref[:, :1]).astype(out_ref.dtype)

        pallas_fn = pl.pallas_call(
            kernel_body,
            out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(m_tiles, n_tiles, g_tiles),
                in_specs=[
                    pl.BlockSpec((g_blk, bm, group_size), lambda m_i, n_i, g_i: (g_i, m_i, 0)),
                    pl.BlockSpec((1, bm, gsum_stride), lambda m_i, n_i, g_i: (g_i, m_i, 0)),
                    pl.BlockSpec((bm, 128), lambda m_i, n_i, g_i: (m_i, 0)),
                    pl.BlockSpec((g_blk, half_gs, bn), lambda m_i, n_i, g_i: (g_i, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i, g_i: (g_i, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i, g_i: (g_i, 0, n_i)),
                ],
                out_specs=pl.BlockSpec((bm, bn), lambda m_i, n_i, g_i: (m_i, n_i)),
                scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary"),
                vmem_limit_bytes=vmem_limit,
            ),
        )

    with jax.named_scope(f"fractional_q4_w4a8_m{bm}_n{bn}_g{g_blk}"):
        out = pallas_fn(x_q, x_gsum_blk, x_scale_128, w_pack, ws_3d, wz_3d)

    return out[:orig_m, :orig_n]


@jax.jit(
    static_argnames=[
        "group_size",
        "tuned_config",
    ]
)
def fractional_q4_matmul_w4a16(
    x: jax.Array,  # [M, K] bf16
    w_pack: jax.Array,  # [G, 128, N] int8
    w_scale: jax.Array,  # [G, N] OR pre-packed [g_tiles, g_blk_pad, N] bf16/fp32
    w_zp_scaled: jax.Array,  # [G, N] OR pre-packed [g_tiles, g_blk_pad, N] bf16/fp32
    *,
    group_size: int = GROUP_SIZE,
    tuned_config: FractionalQ4TunedConfig | None = None,
) -> jax.Array:
    """Pallas TPU W4A16 kernel (BF16 activations, e.g. DFlash2 drafter) sharing the
    exact same K-major split-half int8-packed weight layout & pre-packed 3D scales."""
    orig_m, orig_k = x.shape
    n_groups, half_gs, orig_n = w_pack.shape
    assert half_gs * 2 == group_size
    assert orig_k == n_groups * group_size
    assert w_scale.shape[-1] == orig_n, w_scale.shape
    assert w_zp_scaled.shape[-1] == orig_n, w_zp_scaled.shape

    if tuned_config is None:
        tuned_config = select_tuned_config(orig_m, orig_n, orig_k, mode="w4a16")

    bm = tuned_config.batch_block_size
    bn = tuned_config.out_block_size
    g_blk = tuned_config.groups_per_step
    assert n_groups % g_blk == 0
    g_tiles = n_groups // g_blk
    g_blk_pad = next_multiple(g_blk, 8)

    padded_m = next_multiple(orig_m, bm)
    x_bf16 = x.astype(jnp.bfloat16)
    if padded_m > orig_m:
        x_bf16 = jnp.pad(x_bf16, ((0, padded_m - orig_m), (0, 0)))

    padded_n = next_multiple(orig_n, bn)
    if padded_n > orig_n:
        pad_n = padded_n - orig_n
        w_pack = jnp.pad(w_pack, ((0, 0), (0, 0), (0, pad_n)))
        pad_spec = ((0, 0), (0, 0), (0, pad_n)) if w_scale.ndim == 3 else ((0, 0), (0, pad_n))
        w_scale = jnp.pad(w_scale, pad_spec)
        w_zp_scaled = jnp.pad(w_zp_scaled, pad_spec)

    x_blk = x_bf16.reshape(padded_m, n_groups, group_size)
    x_gsum = jnp.sum(x_blk.astype(jnp.float32), axis=-1)  # [M, G]
    x_g_t = jnp.transpose(x_blk, (1, 0, 2))  # [G, M, 256] bf16

    x_gsum_blk = jnp.transpose(x_gsum.reshape(padded_m, g_tiles, g_blk), (1, 0, 2))
    gsum_stride = next_multiple(g_blk, 128)
    if gsum_stride > g_blk:
        x_gsum_blk = jnp.pad(x_gsum_blk, ((0, 0), (0, 0), (0, gsum_stride - g_blk)))

    ws_3d = _prepare_scale_blocks(w_scale, g_tiles, g_blk, g_blk_pad, n_groups)
    wz_3d = _prepare_scale_blocks(w_zp_scaled, g_tiles, g_blk, g_blk_pad, n_groups)

    m_tiles = padded_m // bm
    n_tiles = padded_n // bn
    vmem_limit = min(get_device_vmem_limit(), 80 * 1024 * 1024)

    if g_tiles == 1:
        def kernel_body_single_k(x_ref, xgs_ref, w_ref, ws_ref, wz_ref, out_ref):
            acc = jnp.zeros((bm, bn), dtype=jnp.float32)
            ws_blk = ws_ref[0].astype(jnp.float32)
            wz_blk = wz_ref[0].astype(jnp.float32)
            xgs_blk = xgs_ref[0]
            for i in range(g_blk):
                w_p = w_ref[i]
                w_lo = ((w_p << jnp.int8(4)) >> jnp.int8(4)).astype(jnp.bfloat16)
                w_hi = (w_p >> jnp.int8(4)).astype(jnp.bfloat16)
                w_256 = jnp.concatenate([w_lo, w_hi], axis=0)
                dot = jax.lax.dot_general(
                    x_ref[i],
                    w_256,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                acc = (
                    acc
                    + dot * ws_blk[i : i + 1, :]
                    + xgs_blk[:, i : i + 1] * wz_blk[i : i + 1, :]
                )
            out_ref[...] = acc.astype(out_ref.dtype)

        pallas_fn = pl.pallas_call(
            kernel_body_single_k,
            out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(m_tiles, n_tiles),
                in_specs=[
                    pl.BlockSpec((g_blk, bm, group_size), lambda m_i, n_i: (0, m_i, 0)),
                    pl.BlockSpec((1, bm, gsum_stride), lambda m_i, n_i: (0, m_i, 0)),
                    pl.BlockSpec((g_blk, half_gs, bn), lambda m_i, n_i: (0, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
                ],
                out_specs=pl.BlockSpec((bm, bn), lambda m_i, n_i: (m_i, n_i)),
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=vmem_limit,
            ),
        )
    else:
        def kernel_body(x_ref, xgs_ref, w_ref, ws_ref, wz_ref, out_ref, acc_ref):
            gid = pl.program_id(2)

            @pl.when(gid == 0)
            def _zero_acc():
                acc_ref[...] = jnp.zeros_like(acc_ref)

            acc = acc_ref[...]
            ws_blk = ws_ref[0].astype(jnp.float32)
            wz_blk = wz_ref[0].astype(jnp.float32)
            xgs_blk = xgs_ref[0]

            for i in range(g_blk):
                w_p = w_ref[i]  # [128, bn] int8
                w_lo = ((w_p << jnp.int8(4)) >> jnp.int8(4)).astype(jnp.bfloat16)
                w_hi = (w_p >> jnp.int8(4)).astype(jnp.bfloat16)
                w_256 = jnp.concatenate([w_lo, w_hi], axis=0)  # [256, bn] bf16
                dot = jax.lax.dot_general(
                    x_ref[i],
                    w_256,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                acc = (
                    acc
                    + dot * ws_blk[i : i + 1, :]
                    + xgs_blk[:, i : i + 1] * wz_blk[i : i + 1, :]
                )

            acc_ref[...] = acc

            @pl.when(gid == g_tiles - 1)
            def _store():
                out_ref[...] = acc.astype(out_ref.dtype)

        pallas_fn = pl.pallas_call(
            kernel_body,
            out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(m_tiles, n_tiles, g_tiles),
                in_specs=[
                    pl.BlockSpec((g_blk, bm, group_size), lambda m_i, n_i, g_i: (g_i, m_i, 0)),
                    pl.BlockSpec((1, bm, gsum_stride), lambda m_i, n_i, g_i: (g_i, m_i, 0)),
                    pl.BlockSpec((g_blk, half_gs, bn), lambda m_i, n_i, g_i: (g_i, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i, g_i: (g_i, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i, g_i: (g_i, 0, n_i)),
                ],
                out_specs=pl.BlockSpec((bm, bn), lambda m_i, n_i, g_i: (m_i, n_i)),
                scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary"),
                vmem_limit_bytes=vmem_limit,
            ),
        )

    with jax.named_scope(f"fractional_q4_w4a16_m{bm}_n{bn}_g{g_blk}"):
        out = pallas_fn(x_g_t, x_gsum_blk, w_pack, ws_3d, wz_3d)

    return out[:orig_m, :orig_n]


def fractional_q4_matmul_packed(
    x: jax.Array,  # [M, K] bf16
    w_pack_i8: jax.Array,  # [G, 128, N] int8 (K-major split-half packed signed int4)
    w_scale: jax.Array,  # [G, N] bf16
    w_zp_scaled: jax.Array,  # [G, N] bf16
    quantize_activation: bool = True,
) -> jax.Array:
    """Entry point accepting K-major split-half int8-packed weights from TorchTPU."""
    if quantize_activation:
        return fractional_q4_matmul_w4a8(x, w_pack_i8, w_scale, w_zp_scaled)
    return fractional_q4_matmul_w4a16(x, w_pack_i8, w_scale, w_zp_scaled)


# Backwards-compatible alias
fractional_q4_matmul_packed_u8 = fractional_q4_matmul_packed
