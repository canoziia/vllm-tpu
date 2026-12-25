# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vllm-tpu contributors
"""Pallas TPU W4A8 / W4A16 matmul kernels for Meta Muse Glimmer 1.5 fractional_q4.

Weight format (fractional_q4, group_size=256):
  Checkpoint stores:
    - weight_packed: uint8 [N, K // 2], low nibble = even col, high nibble = odd col,
      unsigned uint4 code q in [0, 15].
    - weight_scale:  float16 [N, K // 256]
    - weight_offset: float16 [N, K // 256] (fractional zero-point)
  Exact dequantization:
    W[n, k] = (q[n, k] + weight_offset[n, k // 256]) * weight_scale[n, k // 256]

TPU v6e (Trillium) K-major Interleaved INT8-Packed Layout:
  Shift unsigned q in [0, 15] to signed q_s = q - 8 in [-8, 7] via XOR 0x88:
    - Every byte in HF `weight_packed` already stores (even, odd) nibbles, so
      `(weight_packed ^ 0x88)` directly encodes signed two's-complement int4 pairs.
    - Reshaped & transposed to `w_pack: int8 [G, 128, N_pad]`.
    - Precomputed 3D bfloat16 scales (pre-packed at load time for zero-op decode):
        w_scale[g, n]     = bf16(weight_scale[n, g])
        w_zp_scaled[g, n] = bf16((weight_offset[n, g] + 8.0) * weight_scale[n, g])

Execution paths:
  1. Decode & small/medium batches (M <= 2048, or o_proj):
     Fused Pallas TPU W4A8 kernel with zero-cycle `pltpu.bitcast(int4)->int8`,
     in-kernel activation quantization, MXU zero-point matmul outside the K-group
     loop, `sub_n` N-subtiling, and FP32 accumulation (M <= 64) or BF16->FP32
     accumulation (64 < M <= 2048). Achieves 1,420-1,546 GB/s (89-97% HBM) on
     decode with cos = 0.999993-0.999998.
  2. Large compute-bound prefill (M >= 4096 on gate_up/down_proj/qkvg):
     Fast Pallas BF16 dequant-and-rescale fuses group scales + fractional zero
     points into a per-channel INT8 weight tensor (`cos = 0.99993-0.99995` on real
     Muse Glimmer weights), feeding a single native XLA 1,836-TOPS INT8 MXU
     `dot_general` with fused epilogue and XLA-fused activation quantization.
  3. Drafter W4A16 (BF16 activations):
     Shares the exact same K-major interleaved layout with `pltpu.bitcast(int4)->bf16`,
     in-kernel `x_gsum`, and MXU zero-point matmul.
"""

from __future__ import annotations

import os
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
SWIGLU_PAIR_HALF_BN = 768  # Exact divisor of 19968 (26 * 768) & 128/256-aligned; fastest at M=8..128


class FractionalQ4TunedConfig(NamedTuple):
    batch_block_size: int
    out_block_size: int
    groups_per_step: int
    sub_n: int = 0
    acc_bf16: bool = False


def _pick_groups_per_step(n_groups: int, max_groups: int = 13) -> int:
    """Pick largest divisor of n_groups <= max_groups."""
    for g in range(min(n_groups, max_groups), 0, -1):
        if n_groups % g == 0:
            return g
    return 1


def _pick_exact_bn(n_out: int, target_bn: int, min_bn: int = 256) -> int:
    """Pick largest divisor of n_out that is a multiple of 128 and <= target_bn."""
    if n_out % 128 != 0:
        return min(target_bn, next_multiple(n_out, 128))
    upper = (min(n_out, target_bn) // 128) * 128
    for cand in range(upper, min_bn - 1, -128):
        if n_out % cand == 0:
            return cand
    for cand in range(upper + 128, min(n_out, target_bn * 2) + 1, 128):
        if n_out % cand == 0:
            return cand
    return min(target_bn, next_multiple(n_out, 128))


def _pick_sub_n(bn: int) -> int:
    """Pick VREG-friendly exact divisor of bn for MXU/VPU overlap."""
    for cand in (1664, 2176, 2048, 1024):
        if bn > cand and bn % cand == 0:
            return cand
    return bn


def default_groups_per_step(n_groups: int) -> int:
    """Canonical decode groups_per_step matching load-time 3D scale pre-packing.

    - G=26 (qkvg, gate_up, lm_head, drafter): g_blk=26 (single-K-tile, zero acc_ref)
    - G=16 (o_proj): g_blk=16 (single-K-tile)
    - G=78 (down_proj): g_blk=6 (13 small-prologue K-tiles)
    - G=130 (DFlash2 fc): g_blk=13
    """
    if n_groups in (8, 16, 26):
        return n_groups
    if n_groups == 78:
        return 6
    return _pick_groups_per_step(n_groups, max_groups=13)


def select_tuned_config(
    n_batch: int,
    n_out: int,
    n_in: int,
    mode: str = "w4a8",
) -> FractionalQ4TunedConfig:
    """Select TPU v6e-1 tuned (bm, bn, g_blk, sub_n, acc_bf16) for decode & prefill."""
    n_groups = n_in // GROUP_SIZE
    force_fp32 = os.environ.get("VLLM_TPU_FQ4_FP32_ACC", "0") == "1"

    if n_batch <= 32:
        # Decode / speculative verify (memory-bandwidth bound): pure FP32 acc is free.
        bm = 8 if n_batch <= 8 else (16 if n_batch <= 16 else 32)
        g_blk = default_groups_per_step(n_groups)
        acc_bf16 = False
        if n_out == 39936:
            target_bn = 1664
        elif n_out == 8704:
            target_bn = 2176
        elif n_out == 6656:
            # o_proj (G=16) double-buffers 4 N-tiles (bn=1664) for full DMA/MXU overlap;
            # down_proj (G=78) double-buffers across 13 K-tiles (bn=6656).
            target_bn = 6656 if n_groups > 16 else 1664
        else:
            target_bn = 4096
    elif n_batch <= 64:
        bm = 64
        g_blk = default_groups_per_step(n_groups)
        acc_bf16 = (mode == "w4a8") and (not force_fp32)
        if n_out == 39936:
            target_bn = 1664
        elif n_out == 8704:
            target_bn = 2176
        elif n_out == 6656:
            target_bn = 6656 if n_groups > 16 else 1664
        else:
            target_bn = 4096
    else:
        bm = 512 if n_batch >= 512 else (256 if n_batch >= 256 else 128)
        acc_bf16 = (mode == "w4a8") and (not force_fp32)
        if n_groups in (8, 16, 26):
            g_blk = n_groups
        elif n_groups == 78 and n_batch <= 128:
            # Match load-time pre-packed [13, 8, 6656] scales on c=128 decode
            # to eliminate 104 runtime scale reshape/pad copies and keep n_tiles=1.
            g_blk = 6
        else:
            g_blk = _pick_groups_per_step(n_groups, max_groups=13)
        if n_out == 39936:
            target_bn = 1664 if n_batch <= 128 else 3328
        elif n_out == 8704:
            target_bn = 2176 if n_batch <= 128 else 4352
        elif n_out == 6656:
            if n_groups > 16:
                target_bn = 6656
            else:
                target_bn = 1664 if n_batch <= 128 else 3328
        else:
            target_bn = 4096

    bn = _pick_exact_bn(n_out, target_bn, min_bn=128)

    max_vmem_target = min(74 * 1024 * 1024, int(get_device_vmem_limit() * 0.78))
    while True:
        g_tiles = n_groups // g_blk
        x_bytes = (
            bm * (n_in if g_tiles == 1 else g_blk * GROUP_SIZE) * 2 * 2
            + (g_blk * bm * GROUP_SIZE if (mode == "w4a8" and g_tiles == 1) else 0)
        )
        est_bytes = (
            bm * bn * 2 * 2
            + (bm * bn * 4 if g_tiles > 1 else 0)
            + g_blk * 128 * bn * 2
            + x_bytes
            + 256 * _pick_sub_n(bn) * 2
        )
        if est_bytes <= max_vmem_target:
            break
        if bm > 128:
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
        sub_n=_pick_sub_n(bn),
        acc_bf16=acc_bf16,
    )


def pack_hf_uint4_to_i8_kmajor_jax(weight_packed_u8: jax.Array) -> jax.Array:
    """Convert HF fractional_q4 uint8 [N, K // 2] -> K-major interleaved int8 [G, 128, N].

    Low nibble = signed q_s[g, 2*r], high nibble = signed q_s[g, 2*r + 1],
    where q_s = q - 8 in [-8, 7]. Because HF already stores (even, odd) pairs
    per byte, subtracting 8 from both nibbles is simply XOR 0x88.
    """
    n_out, half_k = weight_packed_u8.shape
    k_in = half_k * 2
    n_groups = k_in // GROUP_SIZE
    signed_packed = jnp.bitwise_xor(weight_packed_u8, jnp.uint8(0x88)).astype(jnp.int8)
    return jnp.transpose(signed_packed.reshape(n_out, n_groups, GROUP_SIZE // 2), (1, 2, 0))


def quantize_activations_w4a8(
    x: jax.Array,  # [M, K] bf16/fp32
    group_size: int = GROUP_SIZE,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Dynamic per-token symmetric INT8 quantization + per-group int8 row sums."""
    m, k = x.shape
    n_groups = k // group_size
    x_f32 = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True)
    x_scale = jnp.maximum(amax / 127.0, jnp.float32(2.0**-24))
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
    w_pack: jax.Array,  # [G, 128, N] int8 (interleaved packed signed int4)
    w_scale: jax.Array,  # [G, N] bf16/fp32
    w_zp_scaled: jax.Array,  # [G, N] bf16/fp32 = (offset + 8) * scale
    *,
    quantize_activation: bool = True,
    group_size: int = GROUP_SIZE,
) -> jax.Array:
    """Pure JAX FP32 reference implementing exact fractional_q4 W4A8 / W4A16 math."""
    n_groups, half_gs, n_out = w_pack.shape
    assert half_gs * 2 == group_size
    w_even = ((w_pack << jnp.int8(4)) >> jnp.int8(4)).astype(jnp.float32)
    w_odd = (w_pack >> jnp.int8(4)).astype(jnp.float32)
    w_qs = jnp.stack([w_even, w_odd], axis=2).reshape(n_groups, group_size, n_out)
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


def _recover_2d_scales(w_s: jax.Array, orig_g: int) -> jax.Array:
    """Recover dense [G, N] bf16 scales from either 2D [G, N] or pre-packed 3D [g_tiles, g_blk_pad, N]."""
    if w_s.ndim == 2:
        return w_s.astype(jnp.bfloat16) if w_s.dtype != jnp.bfloat16 else w_s
    pre_tiles = w_s.shape[0]
    pre_g_blk = orig_g // pre_tiles
    s2d = w_s[:, :pre_g_blk, :].reshape(orig_g, w_s.shape[2])
    return s2d.astype(jnp.bfloat16) if s2d.dtype != jnp.bfloat16 else s2d


def _prepare_scale_blocks(
    w_s: jax.Array,  # [G, N_pad] OR pre-packed [g_tiles, g_blk_pad, N_pad]
    g_tiles: int,
    g_blk: int,
    g_blk_pad: int,
    orig_g: int,
) -> jax.Array:
    """Return [g_tiles, g_blk_pad, N_pad] bf16 scales with zero-op fast path for pre-packed 3D."""
    if w_s.ndim == 3:
        if w_s.shape[0] == g_tiles and w_s.shape[1] == g_blk_pad:
            return w_s.astype(jnp.bfloat16) if w_s.dtype != jnp.bfloat16 else w_s
        w_s = _recover_2d_scales(w_s, orig_g)
    s = w_s.astype(jnp.bfloat16).reshape(g_tiles, g_blk, w_s.shape[1])
    if g_blk_pad > g_blk:
        s = jnp.pad(s, ((0, 0), (0, g_blk_pad - g_blk), (0, 0)))
    return s


def _pallas_unpack_perchannel_int8(
    w_pack: jax.Array,  # [G, 128, N] int8
    ws_2d: jax.Array,  # [G, N] bf16
    wz_2d: jax.Array,  # [G, N] bf16
) -> tuple[jax.Array, jax.Array]:
    """Unpack K-major int4 weights & fuse group scale + fractional zero-point into [K, N] int8.

    For each output column n:
      W_real[g, j, n] = q_s[g, j, n] * ws[g, n] + wz[g, n]
      max_abs[n]      = max_g max(|-8 * ws[g, n] + wz[g, n]|, |7 * ws[g, n] + wz[g, n]|)
      eff_s[n]        = max_abs[n] / 127.0
      w_i8[k, n]      = clip(rint(W_real[k, n] / eff_s[n]), -127, 127)
    """
    n_groups, _, orig_n = w_pack.shape
    k_in = n_groups * GROUP_SIZE
    g_pad = next_multiple(n_groups, 8)

    # Pick exact 128-aligned bn that fits [K, bn] int8 comfortably in VMEM.
    if n_groups >= 64:
        target_bn = 512
    elif orig_n == 8704:
        target_bn = 2176
    else:
        target_bn = 1664
    bn = _pick_exact_bn(orig_n, target_bn, min_bn=128)
    padded_n = next_multiple(orig_n, bn)
    if padded_n > orig_n:
        pad_n = padded_n - orig_n
        w_pack = jnp.pad(w_pack, ((0, 0), (0, 0), (0, pad_n)))
        ws_2d = jnp.pad(ws_2d, ((0, 0), (0, pad_n)))
        wz_2d = jnp.pad(wz_2d, ((0, 0), (0, pad_n)))

    ws_p = jnp.pad(ws_2d, ((0, g_pad - n_groups), (0, 0))) if g_pad > n_groups else ws_2d
    wz_p = jnp.pad(wz_2d, ((0, g_pad - n_groups), (0, 0))) if g_pad > n_groups else wz_2d
    n_tiles = padded_n // bn

    def unpack_kernel(w_r, ws_r, wz_r, w_out_r, s_out_r):
        ws_v = ws_r[:n_groups, :].astype(jnp.float32)
        wz_v = wz_r[:n_groups, :].astype(jnp.float32)
        v_lo = jnp.abs(jnp.float32(-8.0) * ws_v + wz_v)
        v_hi = jnp.abs(jnp.float32(7.0) * ws_v + wz_v)
        max_abs = jnp.maximum(
            jnp.max(jnp.maximum(v_lo, v_hi), axis=0, keepdims=True),
            jnp.float32(1e-12),
        )
        eff_s = max_abs * jnp.float32(1.0 / 127.0)
        inv_eff_s = jnp.float32(127.0) / max_abs
        s_out_r[...] = jnp.broadcast_to(eff_s, (8, bn))
        ws_norm = (ws_v * inv_eff_s).astype(jnp.bfloat16)
        wz_norm = (wz_v * inv_eff_s).astype(jnp.bfloat16)
        for g in range(n_groups):
            w_bf = pltpu.bitcast(w_r[g], jnp.int4).astype(jnp.bfloat16)
            w_sc = w_bf * ws_norm[g : g + 1, :] + wz_norm[g : g + 1, :]
            w_out_r[g * GROUP_SIZE : (g + 1) * GROUP_SIZE, :] = jnp.clip(
                jnp.rint(w_sc.astype(jnp.float32)), -127.0, 127.0
            ).astype(jnp.int8)

    w_i8, s_8 = pl.pallas_call(
        unpack_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((k_in, padded_n), jnp.int8),
            jax.ShapeDtypeStruct((8, padded_n), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((n_groups, GROUP_SIZE // 2, bn), lambda n_i: (0, 0, n_i)),
            pl.BlockSpec((g_pad, bn), lambda n_i: (0, n_i)),
            pl.BlockSpec((g_pad, bn), lambda n_i: (0, n_i)),
        ],
        out_specs=(
            pl.BlockSpec((k_in, bn), lambda n_i: (0, n_i)),
            pl.BlockSpec((8, bn), lambda n_i: (0, n_i)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=min(get_device_vmem_limit(), 80 * 1024 * 1024),
        ),
    )(w_pack, ws_p, wz_p)
    return w_i8[:, :orig_n], s_8[0, :orig_n]


def _pallas_unpack_perchannel_int8_swiglu(
    w_pack: jax.Array,  # [G, 128, 2 * N_half] int8, tile-paired per half_bn
    ws_2d: jax.Array,  # [G, 2 * N_half] bf16
    wz_2d: jax.Array,  # [G, 2 * N_half] bf16
    half_bn: int = SWIGLU_PAIR_HALF_BN,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unpack tile-paired int4 gate/up weights directly into contiguous
    ``(w_gate_i8 [K, N_half], w_up_i8 [K, N_half], s_gate [N_half], s_up [N_half])``
    so large prefill GEMMs never pay a 4D reshape/transpose on [M, 2*N_half].
    """
    n_groups, _, orig_n = w_pack.shape
    k_in = n_groups * GROUP_SIZE
    bn = 2 * half_bn
    n_half = orig_n // 2
    n_tiles = n_half // half_bn
    g_pad = next_multiple(n_groups, 8)
    ws_p = jnp.pad(ws_2d, ((0, g_pad - n_groups), (0, 0))) if g_pad > n_groups else ws_2d
    wz_p = jnp.pad(wz_2d, ((0, g_pad - n_groups), (0, 0))) if g_pad > n_groups else wz_2d

    def unpack_kernel(w_r, ws_r, wz_r, wg_out_r, wu_out_r, sg_out_r, su_out_r):
        ws_v = ws_r[:n_groups, :].astype(jnp.float32)
        wz_v = wz_r[:n_groups, :].astype(jnp.float32)
        v_lo = jnp.abs(jnp.float32(-8.0) * ws_v + wz_v)
        v_hi = jnp.abs(jnp.float32(7.0) * ws_v + wz_v)
        max_abs = jnp.maximum(
            jnp.max(jnp.maximum(v_lo, v_hi), axis=0, keepdims=True),
            jnp.float32(1e-12),
        )
        eff_s = max_abs * jnp.float32(1.0 / 127.0)
        inv_eff_s = jnp.float32(127.0) / max_abs
        sg_out_r[...] = jnp.broadcast_to(eff_s[:, :half_bn], (8, half_bn))
        su_out_r[...] = jnp.broadcast_to(eff_s[:, half_bn:], (8, half_bn))
        ws_norm = (ws_v * inv_eff_s).astype(jnp.bfloat16)
        wz_norm = (wz_v * inv_eff_s).astype(jnp.bfloat16)
        for g in range(n_groups):
            w_bf = pltpu.bitcast(w_r[g], jnp.int4).astype(jnp.bfloat16)
            w_sc = w_bf * ws_norm[g : g + 1, :] + wz_norm[g : g + 1, :]
            w_q = jnp.clip(jnp.rint(w_sc.astype(jnp.float32)), -127.0, 127.0).astype(jnp.int8)
            wg_out_r[g * GROUP_SIZE : (g + 1) * GROUP_SIZE, :] = w_q[:, :half_bn]
            wu_out_r[g * GROUP_SIZE : (g + 1) * GROUP_SIZE, :] = w_q[:, half_bn:]

    wg_i8, wu_i8, sg_8, su_8 = pl.pallas_call(
        unpack_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((k_in, n_half), jnp.int8),
            jax.ShapeDtypeStruct((k_in, n_half), jnp.int8),
            jax.ShapeDtypeStruct((8, n_half), jnp.float32),
            jax.ShapeDtypeStruct((8, n_half), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((n_groups, GROUP_SIZE // 2, bn), lambda n_i: (0, 0, n_i)),
            pl.BlockSpec((g_pad, bn), lambda n_i: (0, n_i)),
            pl.BlockSpec((g_pad, bn), lambda n_i: (0, n_i)),
        ],
        out_specs=(
            pl.BlockSpec((k_in, half_bn), lambda n_i: (0, n_i)),
            pl.BlockSpec((k_in, half_bn), lambda n_i: (0, n_i)),
            pl.BlockSpec((8, half_bn), lambda n_i: (0, n_i)),
            pl.BlockSpec((8, half_bn), lambda n_i: (0, n_i)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=min(get_device_vmem_limit(), 80 * 1024 * 1024),
        ),
    )(w_pack, ws_p, wz_p)
    return wg_i8, wu_i8, sg_8[0], su_8[0]


def _should_use_xla_prefill_mxu(orig_m: int, orig_n: int, orig_k: int) -> bool:
    """Use Pallas-unpack + native XLA INT8 MXU GEMM on compute-bound prefill."""
    if os.environ.get("VLLM_TPU_FQ4_EXACT_PREFILL", "0") == "1":
        return False
    # Measured TPU v6e-1 crossovers where native 1,836-TOPS XLA INT8 MXU beats
    # per-group Pallas VPU rescaling:
    #   - M >= 4096: all 4 decoder projections including o_proj (27.3M >= 20M)
    #   - M >= 2048: wide-N projections (qkvg N=8704, gate_up N=39936)
    #   - M >= 1024: gate_up SwiGLU (265.8M >= 200M)
    nk = orig_n * orig_k
    if orig_m >= 4096 and nk >= 20_000_000:
        return True
    if orig_m >= 2048 and nk >= 50_000_000 and orig_n >= 8192:
        return True
    if orig_m >= 1024 and nk >= 200_000_000:
        return True
    return False


@jax.jit(
    static_argnames=[
        "group_size",
        "tuned_config",
    ]
)
def fractional_q4_matmul_w4a8(
    x: jax.Array,  # [M, K] bf16
    w_pack: jax.Array,  # [G, 128, N] int8 (interleaved packed signed int4)
    w_scale: jax.Array,  # [G, N] OR pre-packed [g_tiles, g_blk_pad, N] bf16/fp32
    w_zp_scaled: jax.Array,  # [G, N] OR pre-packed [g_tiles, g_blk_pad, N] bf16/fp32
    *,
    group_size: int = GROUP_SIZE,
    tuned_config: FractionalQ4TunedConfig | None = None,
) -> jax.Array:
    """TPU W4A8 fractional_q4 matmul kernel."""
    orig_m, orig_k = x.shape
    n_groups, half_gs, orig_n = w_pack.shape
    assert half_gs * 2 == group_size
    assert orig_k == n_groups * group_size, f"K mismatch: x={x.shape}, w_pack={w_pack.shape}"
    assert w_scale.shape[-1] == orig_n, w_scale.shape
    assert w_zp_scaled.shape[-1] == orig_n, w_zp_scaled.shape

    x_in = x.astype(jnp.bfloat16) if x.dtype != jnp.bfloat16 else x

    if tuned_config is None and _should_use_xla_prefill_mxu(orig_m, orig_n, orig_k):
        with jax.named_scope(f"fractional_q4_w4a8_mxu_m{orig_m}_n{orig_n}_k{orig_k}"):
            ws_2d = _recover_2d_scales(w_scale, n_groups)
            wz_2d = _recover_2d_scales(w_zp_scaled, n_groups)
            w_i8, eff_s = _pallas_unpack_perchannel_int8(w_pack, ws_2d, wz_2d)
            amax = jnp.max(jnp.abs(x_in), axis=-1, keepdims=True)
            xs = jnp.maximum(
                amax.astype(jnp.float32) * jnp.float32(1.0 / 127.0),
                jnp.float32(2.0**-24),
            )
            inv_xs = (jnp.float32(1.0) / xs).astype(jnp.bfloat16)
            xq = jnp.clip(
                jnp.rint((x_in * inv_xs).astype(jnp.float32)), -127.0, 127.0
            ).astype(jnp.int8)
            m_chunk = 2048
            if orig_m > 4096 and orig_m % m_chunk == 0:
                xq_chunks = xq.reshape(orig_m // m_chunk, m_chunk, orig_k)
                xs_chunks = xs.reshape(orig_m // m_chunk, m_chunk, 1)

                def _scan_body(_, pair):
                    xq_c, xs_c = pair
                    dot_c = jax.lax.dot_general(
                        xq_c,
                        w_i8,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.int32,
                    )
                    out_c = (
                        (dot_c.astype(jnp.float32) * eff_s[None, :]) * xs_c
                    ).astype(x.dtype)
                    return None, out_c

                _, out_chunks = jax.lax.scan(_scan_body, None, (xq_chunks, xs_chunks))
                return out_chunks.reshape(orig_m, orig_n)
            dot = jax.lax.dot_general(
                xq,
                w_i8,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.int32,
            )
            out = ((dot.astype(jnp.float32) * eff_s[None, :]) * xs).astype(x.dtype)
            return out

    if tuned_config is None:
        tuned_config = select_tuned_config(orig_m, orig_n, orig_k, mode="w4a8")

    bm = tuned_config.batch_block_size
    bn = tuned_config.out_block_size
    g_blk = tuned_config.groups_per_step
    sub_n = tuned_config.sub_n if tuned_config.sub_n > 0 else _pick_sub_n(bn)
    acc_bf16 = tuned_config.acc_bf16
    assert n_groups % g_blk == 0, f"G={n_groups} must divide g_blk={g_blk}"
    g_tiles = n_groups // g_blk
    g_blk_pad = next_multiple(g_blk, 8)
    gsum_pad = next_multiple(g_blk, 128)

    padded_m = next_multiple(orig_m, bm)
    if padded_m > orig_m:
        x_in = jnp.pad(x_in, ((0, padded_m - orig_m), (0, 0)))

    padded_n = next_multiple(orig_n, bn)
    if padded_n > orig_n:
        pad_n = padded_n - orig_n
        w_pack = jnp.pad(w_pack, ((0, 0), (0, 0), (0, pad_n)))
        pad_spec = ((0, 0), (0, 0), (0, pad_n)) if w_scale.ndim == 3 else ((0, 0), (0, pad_n))
        w_scale = jnp.pad(w_scale, pad_spec)
        w_zp_scaled = jnp.pad(w_zp_scaled, pad_spec)

    ws_3d = _prepare_scale_blocks(w_scale, g_tiles, g_blk, g_blk_pad, n_groups)
    wz_3d = _prepare_scale_blocks(w_zp_scaled, g_tiles, g_blk, g_blk_pad, n_groups)

    m_tiles = padded_m // bm
    n_tiles = padded_n // bn
    n_chunks = bn // sub_n if (bn % sub_n == 0 and bn > sub_n) else 1
    csz = bn // n_chunks
    vmem_limit = min(get_device_vmem_limit(), 80 * 1024 * 1024)

    if g_tiles == 1:
        def kernel_single_k(x_r, w_r, ws_r, wz_r, out_r, xq_s, xgs_s, xs_s):
            n_i = pl.program_id(1)

            @pl.when(n_i == 0)
            def _quant_x():
                xv = x_r[...].astype(jnp.float32)
                amax = jnp.max(jnp.abs(xv), axis=-1, keepdims=True)
                xs = jnp.maximum(amax / 127.0, jnp.float32(2.0**-24))
                xs_s[...] = jnp.broadcast_to(xs, (bm, 128))
                inv_xs = 1.0 / xs
                gsums = []
                for i in range(g_blk):
                    xq_i = jnp.clip(
                        jnp.rint(xv[:, i * group_size : (i + 1) * group_size] * inv_xs),
                        -127.0,
                        127.0,
                    ).astype(jnp.int8)
                    xq_s[i, :, :] = xq_i
                    gsums.append(
                        jnp.sum(xq_i.astype(jnp.int32), axis=-1, keepdims=True).astype(
                            jnp.bfloat16
                        )
                    )
                if g_blk_pad > g_blk:
                    gsums.append(jnp.zeros((bm, g_blk_pad - g_blk), dtype=jnp.bfloat16))
                xgs_s[:, :g_blk_pad] = jnp.concatenate(gsums, axis=-1)

            ws_v = ws_r[0]
            wz_v = wz_r[0]
            xgs_v = xgs_s[:, :g_blk_pad]
            xs_v = xs_s[:, :1]
            acc_dtype = jnp.bfloat16 if acc_bf16 else jnp.float32
            chunks = []
            for c in range(n_chunks):
                c0, c1 = c * csz, (c + 1) * csz
                acc = jnp.zeros((bm, csz), dtype=acc_dtype)
                for i in range(g_blk):
                    w_i8 = pltpu.bitcast(w_r[i, :, c0:c1], jnp.int4).astype(jnp.int8)
                    dot = jax.lax.dot_general(
                        xq_s[i],
                        w_i8,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.int32,
                    )
                    if acc_bf16:
                        acc = acc + dot.astype(jnp.bfloat16) * ws_v[i : i + 1, c0:c1]
                    else:
                        acc = (
                            acc
                            + dot.astype(jnp.float32)
                            * ws_v[i : i + 1, c0:c1].astype(jnp.float32)
                        )
                zp = jax.lax.dot_general(
                    xgs_v,
                    wz_v[:g_blk_pad, c0:c1],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                chunks.append(((acc.astype(jnp.float32) + zp) * xs_v).astype(out_r.dtype))
            out_r[...] = jnp.concatenate(chunks, axis=1) if n_chunks > 1 else chunks[0]

        pallas_fn = pl.pallas_call(
            kernel_single_k,
            out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(m_tiles, n_tiles),
                in_specs=[
                    pl.BlockSpec((bm, orig_k), lambda m_i, n_i: (m_i, 0)),
                    pl.BlockSpec((g_blk, half_gs, bn), lambda m_i, n_i: (0, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
                ],
                out_specs=pl.BlockSpec((bm, bn), lambda m_i, n_i: (m_i, n_i)),
                scratch_shapes=[
                    pltpu.VMEM((g_blk, bm, group_size), jnp.int8),
                    pltpu.VMEM((bm, gsum_pad), jnp.bfloat16),
                    pltpu.VMEM((bm, 128), jnp.float32),
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary"),
                vmem_limit_bytes=vmem_limit,
            ),
        )
        with jax.named_scope(f"fractional_q4_w4a8_m{bm}_n{bn}_g{g_blk}"):
            out = pallas_fn(x_in, w_pack, ws_3d, wz_3d)
    else:
        amax = jnp.max(jnp.abs(x_in), axis=-1, keepdims=True)
        xs = jnp.maximum(amax.astype(jnp.float32) * jnp.float32(1.0 / 127.0), jnp.float32(2.0**-24))
        xs_128 = jnp.broadcast_to(xs, (padded_m, 128))
        inv_xs_128 = jnp.broadcast_to(1.0 / xs, (padded_m, 128))

        def kernel_multi_k(x_r, xs_r, inv_xs_r, w_r, ws_r, wz_r, out_r, acc_r):
            gid = pl.program_id(2)

            @pl.when(gid == 0)
            def _zero_acc():
                acc_r[...] = jnp.zeros_like(acc_r)

            xv = x_r[...].astype(jnp.float32)
            inv_xs = inv_xs_r[:, :1]
            xq_list = []
            gsums = []
            for i in range(g_blk):
                xq_i = jnp.clip(
                    jnp.rint(xv[:, i * group_size : (i + 1) * group_size] * inv_xs),
                    -127.0,
                    127.0,
                ).astype(jnp.int8)
                xq_list.append(xq_i)
                gsums.append(
                    jnp.sum(xq_i.astype(jnp.int32), axis=-1, keepdims=True).astype(
                        jnp.bfloat16
                    )
                )
            if g_blk_pad > g_blk:
                gsums.append(jnp.zeros((bm, g_blk_pad - g_blk), dtype=jnp.bfloat16))
            xgs_v = jnp.concatenate(gsums, axis=-1)

            acc_all = acc_r[...]
            ws_v = ws_r[0]
            wz_v = wz_r[0]
            chunks = []
            for c in range(n_chunks):
                c0, c1 = c * csz, (c + 1) * csz
                sub = acc_all[:, c0:c1]
                if acc_bf16:
                    sub_bf = jnp.zeros((bm, csz), dtype=jnp.bfloat16)
                    for i in range(g_blk):
                        w_i8 = pltpu.bitcast(w_r[i, :, c0:c1], jnp.int4).astype(jnp.int8)
                        dot = jax.lax.dot_general(
                            xq_list[i],
                            w_i8,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.int32,
                        )
                        sub_bf = sub_bf + dot.astype(jnp.bfloat16) * ws_v[i : i + 1, c0:c1]
                    zp = jax.lax.dot_general(
                        xgs_v,
                        wz_v[:g_blk_pad, c0:c1],
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    sub = sub + sub_bf.astype(jnp.float32) + zp
                else:
                    for i in range(g_blk):
                        w_i8 = pltpu.bitcast(w_r[i, :, c0:c1], jnp.int4).astype(jnp.int8)
                        dot = jax.lax.dot_general(
                            xq_list[i],
                            w_i8,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.int32,
                        )
                        sub = (
                            sub
                            + dot.astype(jnp.float32)
                            * ws_v[i : i + 1, c0:c1].astype(jnp.float32)
                        )
                    zp = jax.lax.dot_general(
                        xgs_v,
                        wz_v[:g_blk_pad, c0:c1],
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    sub = sub + zp
                chunks.append(sub)
            acc_all = jnp.concatenate(chunks, axis=1) if n_chunks > 1 else chunks[0]
            acc_r[...] = acc_all

            @pl.when(gid == g_tiles - 1)
            def _store():
                out_r[...] = (acc_all * xs_r[:, :1]).astype(out_r.dtype)

        pallas_fn = pl.pallas_call(
            kernel_multi_k,
            out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(m_tiles, n_tiles, g_tiles),
                in_specs=[
                    pl.BlockSpec((bm, g_blk * group_size), lambda m_i, n_i, g_i: (m_i, g_i)),
                    pl.BlockSpec((bm, 128), lambda m_i, n_i, g_i: (m_i, 0)),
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
            out = pallas_fn(x_in, xs_128, inv_xs_128, w_pack, ws_3d, wz_3d)

    return out[:orig_m, :orig_n]


@jax.jit(
    static_argnames=[
        "group_size",
        "half_bn",
    ]
)
def fractional_q4_matmul_w4a8_swiglu(
    x: jax.Array,  # [M, K] bf16
    w_pack: jax.Array,  # [G, 128, 2 * N_half] int8, tile-paired [gate_tile, up_tile] per half_bn
    w_scale: jax.Array,  # [G, 2 * N_half] or [g_tiles, g_blk_pad, 2 * N_half] bf16
    w_zp_scaled: jax.Array,  # [G, 2 * N_half] or [g_tiles, g_blk_pad, 2 * N_half] bf16
    *,
    group_size: int = GROUP_SIZE,
    half_bn: int = SWIGLU_PAIR_HALF_BN,
) -> jax.Array:
    """Fused W4A8 gate_up_proj + SiLU(gate) * up Pallas TPU kernel.

    Weights are tile-paired once at load time into ``n_tiles = N_half // half_bn``
    contiguous blocks of width ``bn = 2 * half_bn`` where ``[0:half_bn]`` is gate
    and ``[half_bn:2*half_bn]`` is up. The K-group inner loop performs ONE single
    ``bitcast(int4)->int8 + dot_general`` on ``[256, bn]`` per group and computes
    ``silu(gate) * up`` in FP32 VREGs before storing half as many output bytes.
    """
    orig_m, orig_k = x.shape
    n_groups, half_gs, orig_n = w_pack.shape
    assert half_gs * 2 == group_size
    assert orig_k == n_groups * group_size
    assert orig_n % (2 * half_bn) == 0, f"orig_n={orig_n} must divide 2*half_bn={2 * half_bn}"
    n_half = orig_n // 2
    bn = 2 * half_bn
    n_tiles = n_half // half_bn

    x_in = x.astype(jnp.bfloat16) if x.dtype != jnp.bfloat16 else x

    if _should_use_xla_prefill_mxu(orig_m, orig_n, orig_k):
        with jax.named_scope(f"fractional_q4_w4a8_swiglu_mxu_m{orig_m}_n{n_half}_k{orig_k}"):
            ws_2d = _recover_2d_scales(w_scale, n_groups)
            wz_2d = _recover_2d_scales(w_zp_scaled, n_groups)
            wg_i8, wu_i8, sg, su = _pallas_unpack_perchannel_int8_swiglu(
                w_pack, ws_2d, wz_2d, half_bn=half_bn
            )
            amax = jnp.max(jnp.abs(x_in), axis=-1, keepdims=True)
            xs = jnp.maximum(
                amax.astype(jnp.float32) * jnp.float32(1.0 / 127.0),
                jnp.float32(2.0**-24),
            )
            inv_xs = (jnp.float32(1.0) / xs).astype(jnp.bfloat16)
            xq = jnp.clip(
                jnp.rint((x_in * inv_xs).astype(jnp.float32)), -127.0, 127.0
            ).astype(jnp.int8)
            m_chunk = 2048
            if orig_m > 4096 and orig_m % m_chunk == 0:
                xq_chunks = xq.reshape(orig_m // m_chunk, m_chunk, orig_k)
                xs_chunks = xs.reshape(orig_m // m_chunk, m_chunk, 1)

                def _swiglu_scan_body(_, pair):
                    xq_c, xs_c = pair
                    dot_g = jax.lax.dot_general(
                        xq_c,
                        wg_i8,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.int32,
                    )
                    dot_u = jax.lax.dot_general(
                        xq_c,
                        wu_i8,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.int32,
                    )
                    gv = (dot_g.astype(jnp.float32) * sg[None, :]) * xs_c
                    uv = (dot_u.astype(jnp.float32) * su[None, :]) * xs_c
                    return None, (gv * jax.nn.sigmoid(gv) * uv).astype(x.dtype)

                _, out_chunks = jax.lax.scan(
                    _swiglu_scan_body, None, (xq_chunks, xs_chunks)
                )
                return out_chunks.reshape(orig_m, n_half)
            dot_g = jax.lax.dot_general(
                xq, wg_i8, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32
            )
            dot_u = jax.lax.dot_general(
                xq, wu_i8, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32
            )
            gv = (dot_g.astype(jnp.float32) * sg[None, :]) * xs
            uv = (dot_u.astype(jnp.float32) * su[None, :]) * xs
            return (gv * jax.nn.sigmoid(gv) * uv).astype(x.dtype)

    force_fp32 = os.environ.get("VLLM_TPU_FQ4_FP32_ACC", "0") == "1"
    if orig_m <= 8:
        bm = 8
        acc_bf16 = False
    elif orig_m <= 16:
        bm = 16
        acc_bf16 = False
    elif orig_m <= 32:
        bm = 32
        acc_bf16 = False
    elif orig_m <= 64:
        bm = 64
        acc_bf16 = not force_fp32
    else:
        bm = 512 if orig_m >= 512 else (256 if orig_m >= 256 else 128)
        acc_bf16 = not force_fp32

    g_blk = n_groups
    g_blk_pad = next_multiple(g_blk, 8)
    gsum_pad = next_multiple(g_blk, 128)
    padded_m = next_multiple(orig_m, bm)
    if padded_m > orig_m:
        x_in = jnp.pad(x_in, ((0, padded_m - orig_m), (0, 0)))

    ws_3d = _prepare_scale_blocks(w_scale, 1, g_blk, g_blk_pad, n_groups)
    wz_3d = _prepare_scale_blocks(w_zp_scaled, 1, g_blk, g_blk_pad, n_groups)

    m_tiles = padded_m // bm
    vmem_limit = min(get_device_vmem_limit(), 80 * 1024 * 1024)

    def kernel_swiglu_single_k(x_r, w_r, ws_r, wz_r, out_r, xq_s, xgs_s, xs_s):
        n_i = pl.program_id(1)

        @pl.when(n_i == 0)
        def _quant_x():
            xv = x_r[...].astype(jnp.float32)
            amax = jnp.max(jnp.abs(xv), axis=-1, keepdims=True)
            xs = jnp.maximum(amax / 127.0, jnp.float32(2.0**-24))
            xs_s[...] = jnp.broadcast_to(xs, (bm, 128))
            inv_xs = 1.0 / xs
            gsums = []
            for i in range(g_blk):
                xq_i = jnp.clip(
                    jnp.rint(xv[:, i * group_size : (i + 1) * group_size] * inv_xs),
                    -127.0,
                    127.0,
                ).astype(jnp.int8)
                xq_s[i, :, :] = xq_i
                gsums.append(
                    jnp.sum(xq_i.astype(jnp.int32), axis=-1, keepdims=True).astype(
                        jnp.bfloat16
                    )
                )
            if g_blk_pad > g_blk:
                gsums.append(jnp.zeros((bm, g_blk_pad - g_blk), dtype=jnp.bfloat16))
            xgs_s[:, :g_blk_pad] = jnp.concatenate(gsums, axis=-1)

        ws_v = ws_r[0]
        wz_v = wz_r[0]
        xgs_v = xgs_s[:, :g_blk_pad]
        xs_v = xs_s[:, :1]
        acc_dtype = jnp.bfloat16 if acc_bf16 else jnp.float32
        acc = jnp.zeros((bm, bn), dtype=acc_dtype)
        for i in range(g_blk):
            w_i8 = pltpu.bitcast(w_r[i], jnp.int4).astype(jnp.int8)
            dot = jax.lax.dot_general(
                xq_s[i],
                w_i8,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.int32,
            )
            if acc_bf16:
                acc = acc + dot.astype(jnp.bfloat16) * ws_v[i : i + 1, :]
            else:
                acc = (
                    acc
                    + dot.astype(jnp.float32) * ws_v[i : i + 1, :].astype(jnp.float32)
                )
        zp = jax.lax.dot_general(
            xgs_v,
            wz_v[:g_blk_pad, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        val = (acc.astype(jnp.float32) + zp) * xs_v
        gv = val[:, :half_bn]
        uv = val[:, half_bn:]
        out_r[...] = (gv * jax.nn.sigmoid(gv) * uv).astype(out_r.dtype)

    pallas_fn = pl.pallas_call(
        kernel_swiglu_single_k,
        out_shape=jax.ShapeDtypeStruct((padded_m, n_half), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m_tiles, n_tiles),
            in_specs=[
                pl.BlockSpec((bm, orig_k), lambda m_i, n_i: (m_i, 0)),
                pl.BlockSpec((g_blk, half_gs, bn), lambda m_i, n_i: (0, 0, n_i)),
                pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
                pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
            ],
            out_specs=pl.BlockSpec((bm, half_bn), lambda m_i, n_i: (m_i, n_i)),
            scratch_shapes=[
                pltpu.VMEM((g_blk, bm, group_size), jnp.int8),
                pltpu.VMEM((bm, gsum_pad), jnp.bfloat16),
                pltpu.VMEM((bm, 128), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=vmem_limit,
        ),
    )
    with jax.named_scope(f"fractional_q4_w4a8_swiglu_m{bm}_n{half_bn}_g{g_blk}"):
        out = pallas_fn(x_in, w_pack, ws_3d, wz_3d)
    return out[:orig_m, :n_half]


def fractional_q4_mlp_w4a8_prefill(
    x: jax.Array,  # [M, K] bf16 (M >= 4096, M % m_chunk == 0)
    w_gu_pack: jax.Array,  # [G_in, 128, 2 * N_half] int8, tile-paired per half_bn
    w_gu_scale: jax.Array,
    w_gu_zp: jax.Array,
    w_dn_pack: jax.Array,  # [G_mid, 128, K] int8
    w_dn_scale: jax.Array,
    w_dn_zp: jax.Array,
    *,
    group_size: int = GROUP_SIZE,
    half_bn: int = SWIGLU_PAIR_HALF_BN,
    m_chunk: int = 1024,
) -> jax.Array:
    """Memory-bounded fused W4A8 prefill MLP: gate_up + SiLU*up + down_proj.

    Splits intermediate_size (N_half) into two halves via jax.lax.fori_loop and
    streams M in m_chunk=1024 blocks via jax.lax.scan, so:
      - Only half of unpacked gate/up/down int8 weights (~200 MiB) live at once.
      - int32 dot accumulators stay at [1024, N_half/2] (~41 MiB each).
      - The full [M, N_half] BF16 intermediate tensor is NEVER materialized in HBM.
    Total transient MLP workspace is ~0.33 GiB (M=4096) / ~0.39 GiB (M=8192).
    """
    orig_m, orig_k = x.shape
    n_groups_in, half_gs_in, gu_orig_n = w_gu_pack.shape
    n_groups_mid, half_gs_mid, dn_orig_n = w_dn_pack.shape
    assert half_gs_in * 2 == group_size and half_gs_mid * 2 == group_size
    assert orig_k == n_groups_in * group_size
    assert dn_orig_n == orig_k
    n_half = gu_orig_n // 2
    assert n_half == n_groups_mid * group_size
    n_tiles = n_half // half_bn
    assert n_tiles % 2 == 0 and (n_half // 2) % group_size == 0
    assert orig_m % m_chunk == 0

    half_cols = n_half // 2
    half_packed_cols = gu_orig_n // 2
    half_groups = half_cols // group_size
    num_m_chunks = orig_m // m_chunk

    x_in = x.astype(jnp.bfloat16) if x.dtype != jnp.bfloat16 else x
    with jax.named_scope(f"fractional_q4_mlp_prefill_m{orig_m}_k{orig_k}_n{n_half}"):
        amax = jnp.max(jnp.abs(x_in), axis=-1, keepdims=True)
        xs = jnp.maximum(
            amax.astype(jnp.float32) * jnp.float32(1.0 / 127.0),
            jnp.float32(2.0**-24),
        )
        inv_xs = (jnp.float32(1.0) / xs).astype(jnp.bfloat16)
        xq = jnp.clip(
            jnp.rint((x_in * inv_xs).astype(jnp.float32)), -127.0, 127.0
        ).astype(jnp.int8)
        xq_chunks = xq.reshape(num_m_chunks, m_chunk, orig_k)
        xs_chunks = xs.reshape(num_m_chunks, m_chunk, 1)

        gu_ws_2d = _recover_2d_scales(w_gu_scale, n_groups_in)
        gu_wz_2d = _recover_2d_scales(w_gu_zp, n_groups_in)
        dn_ws_2d = _recover_2d_scales(w_dn_scale, n_groups_mid)
        dn_wz_2d = _recover_2d_scales(w_dn_zp, n_groups_mid)

        def _half_body(h_idx, out_acc):
            col_off = h_idx * half_packed_cols
            grp_off = h_idx * half_groups
            w_gu_h = jax.lax.dynamic_slice(
                w_gu_pack, (0, 0, col_off), (n_groups_in, half_gs_in, half_packed_cols)
            )
            ws_gu_h = jax.lax.dynamic_slice(
                gu_ws_2d, (0, col_off), (n_groups_in, half_packed_cols)
            )
            wz_gu_h = jax.lax.dynamic_slice(
                gu_wz_2d, (0, col_off), (n_groups_in, half_packed_cols)
            )
            wg_h, wu_h, sg_h, su_h = _pallas_unpack_perchannel_int8_swiglu(
                w_gu_h, ws_gu_h, wz_gu_h, half_bn=half_bn
            )

            w_dn_h = jax.lax.dynamic_slice(
                w_dn_pack, (grp_off, 0, 0), (half_groups, half_gs_mid, orig_k)
            )
            ws_dn_h = jax.lax.dynamic_slice(
                dn_ws_2d, (grp_off, 0), (half_groups, orig_k)
            )
            wz_dn_h = jax.lax.dynamic_slice(
                dn_wz_2d, (grp_off, 0), (half_groups, orig_k)
            )
            wd_h, sd_h = _pallas_unpack_perchannel_int8(w_dn_h, ws_dn_h, wz_dn_h)

            def _chunk_body(_, triple):
                xq_c, xs_c, acc_c = triple
                dot_g = jax.lax.dot_general(
                    xq_c,
                    wg_h,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.int32,
                )
                dot_u = jax.lax.dot_general(
                    xq_c,
                    wu_h,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.int32,
                )
                gv = (dot_g.astype(jnp.float32) * sg_h[None, :]) * xs_c
                uv = (dot_u.astype(jnp.float32) * su_h[None, :]) * xs_c
                h_c = gv * jax.nn.sigmoid(gv) * uv
                h_amax = jnp.max(jnp.abs(h_c), axis=-1, keepdims=True)
                hs_c = jnp.maximum(
                    h_amax * jnp.float32(1.0 / 127.0), jnp.float32(2.0**-24)
                )
                hq_c = jnp.clip(
                    jnp.rint(h_c * (jnp.float32(1.0) / hs_c)), -127.0, 127.0
                ).astype(jnp.int8)
                dot_d = jax.lax.dot_general(
                    hq_c,
                    wd_h,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.int32,
                )
                d_c = (dot_d.astype(jnp.float32) * sd_h[None, :]) * hs_c
                return None, (acc_c.astype(jnp.float32) + d_c).astype(x.dtype)

            _, updated = jax.lax.scan(
                _chunk_body, None, (xq_chunks, xs_chunks, out_acc)
            )
            return updated

        init_acc = jnp.zeros((num_m_chunks, m_chunk, orig_k), dtype=x.dtype)
        final_acc = jax.lax.fori_loop(0, 2, _half_body, init_acc)
        return final_acc.reshape(orig_m, orig_k)


@jax.jit(
    static_argnames=[
        "group_size",
        "tuned_config",
    ]
)
def fractional_q4_matmul_w4a16(
    x: jax.Array,  # [M, K] bf16
    w_pack: jax.Array,  # [G, 128, N] int8 (interleaved packed signed int4)
    w_scale: jax.Array,  # [G, N] OR pre-packed [g_tiles, g_blk_pad, N] bf16/fp32
    w_zp_scaled: jax.Array,  # [G, N] OR pre-packed [g_tiles, g_blk_pad, N] bf16/fp32
    *,
    group_size: int = GROUP_SIZE,
    tuned_config: FractionalQ4TunedConfig | None = None,
) -> jax.Array:
    """Pallas TPU W4A16 kernel (BF16 activations, e.g. DFlash2 drafter) sharing the
    K-major interleaved int8-packed weight layout, bitcast(int4)->bf16 unpack,
    in-kernel x_gsum, and MXU zero-point matmul."""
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
    sub_n = tuned_config.sub_n if tuned_config.sub_n > 0 else _pick_sub_n(bn)
    assert n_groups % g_blk == 0
    g_tiles = n_groups // g_blk
    g_blk_pad = next_multiple(g_blk, 8)
    gsum_pad = next_multiple(g_blk, 128)

    padded_m = next_multiple(orig_m, bm)
    x_bf16 = x.astype(jnp.bfloat16) if x.dtype != jnp.bfloat16 else x
    if padded_m > orig_m:
        x_bf16 = jnp.pad(x_bf16, ((0, padded_m - orig_m), (0, 0)))

    padded_n = next_multiple(orig_n, bn)
    if padded_n > orig_n:
        pad_n = padded_n - orig_n
        w_pack = jnp.pad(w_pack, ((0, 0), (0, 0), (0, pad_n)))
        pad_spec = ((0, 0), (0, 0), (0, pad_n)) if w_scale.ndim == 3 else ((0, 0), (0, pad_n))
        w_scale = jnp.pad(w_scale, pad_spec)
        w_zp_scaled = jnp.pad(w_zp_scaled, pad_spec)

    ws_3d = _prepare_scale_blocks(w_scale, g_tiles, g_blk, g_blk_pad, n_groups)
    wz_3d = _prepare_scale_blocks(w_zp_scaled, g_tiles, g_blk, g_blk_pad, n_groups)

    m_tiles = padded_m // bm
    n_tiles = padded_n // bn
    n_chunks = bn // sub_n if (bn % sub_n == 0 and bn > sub_n) else 1
    csz = bn // n_chunks
    vmem_limit = min(get_device_vmem_limit(), 80 * 1024 * 1024)

    if g_tiles == 1:
        def kernel_single_k(x_r, w_r, ws_r, wz_r, out_r, xgs_s):
            n_i = pl.program_id(1)
            xv = x_r[...]

            @pl.when(n_i == 0)
            def _sum_x():
                gsums = []
                for i in range(g_blk):
                    xg = xv[:, i * group_size : (i + 1) * group_size].astype(jnp.float32)
                    gsums.append(
                        jnp.sum(xg, axis=-1, keepdims=True).astype(jnp.bfloat16)
                    )
                if g_blk_pad > g_blk:
                    gsums.append(jnp.zeros((bm, g_blk_pad - g_blk), dtype=jnp.bfloat16))
                xgs_s[:, :g_blk_pad] = jnp.concatenate(gsums, axis=-1)

            ws_v = ws_r[0]
            wz_v = wz_r[0]
            xgs_v = xgs_s[:, :g_blk_pad]
            chunks = []
            for c in range(n_chunks):
                c0, c1 = c * csz, (c + 1) * csz
                acc = jnp.zeros((bm, csz), dtype=jnp.float32)
                for i in range(g_blk):
                    w_bf16 = pltpu.bitcast(w_r[i, :, c0:c1], jnp.int4).astype(jnp.bfloat16)
                    dot = jax.lax.dot_general(
                        xv[:, i * group_size : (i + 1) * group_size],
                        w_bf16,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    acc = acc + dot * ws_v[i : i + 1, c0:c1].astype(jnp.float32)
                zp = jax.lax.dot_general(
                    xgs_v,
                    wz_v[:g_blk_pad, c0:c1],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                chunks.append((acc + zp).astype(out_r.dtype))
            out_r[...] = jnp.concatenate(chunks, axis=1) if n_chunks > 1 else chunks[0]

        pallas_fn = pl.pallas_call(
            kernel_single_k,
            out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(m_tiles, n_tiles),
                in_specs=[
                    pl.BlockSpec((bm, orig_k), lambda m_i, n_i: (m_i, 0)),
                    pl.BlockSpec((g_blk, half_gs, bn), lambda m_i, n_i: (0, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
                    pl.BlockSpec((1, g_blk_pad, bn), lambda m_i, n_i: (0, 0, n_i)),
                ],
                out_specs=pl.BlockSpec((bm, bn), lambda m_i, n_i: (m_i, n_i)),
                scratch_shapes=[pltpu.VMEM((bm, gsum_pad), jnp.bfloat16)],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary"),
                vmem_limit_bytes=vmem_limit,
            ),
        )
    else:
        def kernel_multi_k(x_r, w_r, ws_r, wz_r, out_r, acc_r):
            gid = pl.program_id(2)

            @pl.when(gid == 0)
            def _zero_acc():
                acc_r[...] = jnp.zeros_like(acc_r)

            xv = x_r[...]
            gsums = []
            for i in range(g_blk):
                xg = xv[:, i * group_size : (i + 1) * group_size].astype(jnp.float32)
                gsums.append(jnp.sum(xg, axis=-1, keepdims=True).astype(jnp.bfloat16))
            if g_blk_pad > g_blk:
                gsums.append(jnp.zeros((bm, g_blk_pad - g_blk), dtype=jnp.bfloat16))
            xgs_v = jnp.concatenate(gsums, axis=-1)

            acc_all = acc_r[...]
            ws_v = ws_r[0]
            wz_v = wz_r[0]
            chunks = []
            for c in range(n_chunks):
                c0, c1 = c * csz, (c + 1) * csz
                sub = acc_all[:, c0:c1]
                for i in range(g_blk):
                    w_bf16 = pltpu.bitcast(w_r[i, :, c0:c1], jnp.int4).astype(jnp.bfloat16)
                    dot = jax.lax.dot_general(
                        xv[:, i * group_size : (i + 1) * group_size],
                        w_bf16,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    sub = sub + dot * ws_v[i : i + 1, c0:c1].astype(jnp.float32)
                zp = jax.lax.dot_general(
                    xgs_v,
                    wz_v[:g_blk_pad, c0:c1],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                chunks.append(sub + zp)
            acc_all = jnp.concatenate(chunks, axis=1) if n_chunks > 1 else chunks[0]
            acc_r[...] = acc_all

            @pl.when(gid == g_tiles - 1)
            def _store():
                out_r[...] = acc_all.astype(out_r.dtype)

        pallas_fn = pl.pallas_call(
            kernel_multi_k,
            out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(m_tiles, n_tiles, g_tiles),
                in_specs=[
                    pl.BlockSpec((bm, g_blk * group_size), lambda m_i, n_i, g_i: (m_i, g_i)),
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
        out = pallas_fn(x_bf16, w_pack, ws_3d, wz_3d)

    return out[:orig_m, :orig_n]


def fractional_q4_matmul_packed(
    x: jax.Array,  # [M, K] bf16
    w_pack_i8: jax.Array,  # [G, 128, N] int8 (K-major interleaved packed signed int4)
    w_scale: jax.Array,  # [G, N] or [g_tiles, g_blk_pad, N] bf16
    w_zp_scaled: jax.Array,  # [G, N] or [g_tiles, g_blk_pad, N] bf16
    quantize_activation: bool = True,
) -> jax.Array:
    """Entry point accepting K-major interleaved int8-packed weights from TorchTPU."""
    if quantize_activation:
        return fractional_q4_matmul_w4a8(x, w_pack_i8, w_scale, w_zp_scaled)
    return fractional_q4_matmul_w4a16(x, w_pack_i8, w_scale, w_zp_scaled)


# Backwards-compatible alias
fractional_q4_matmul_packed_u8 = fractional_q4_matmul_packed
