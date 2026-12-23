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

Algebraic transformation for TPU v6e-1 INT8 MXU (256x256, 1,836 TOPS INT8):
  Shift unsigned q in [0, 15] to signed q_s = q - 8 in [-8, 7] (native jnp.int4).
  Precompute at load time:
    w_zp_scaled[g, 0, n] = (weight_offset[n, g] + 8.0) * weight_scale[n, g]
    w_scale[g, 0, n]     = weight_scale[n, g]
  Then:
    W[n, k] = q_s[n, k] * w_scale[g, 0, n] + w_zp_scaled[g, 0, n]

  For W4A8 (dynamic per-token symmetric INT8 activations, matching QAT spec):
    s_x[b]     = fp16(max(amax(x[b]) / 127.0, 2^-24))
    x_q[b, k]  = clip(rtne(x[b, k] / s_x[b]), -127, 127)    (int8)
    r[b, g]    = sum_{k in group g} x_q[b, k]               (fp32, [B, K // 256])
    y[b, n]    = s_x[b] * sum_g (
                     dot_int32(x_q[b, g], q_s[n, g]) * w_scale[g, 0, n]
                     + r[b, g] * w_zp_scaled[g, 0, n]
                 )

  For W4A16 (unquantized BF16 activations, e.g. DFlash2 drafter):
    r[b, g]    = sum_{k in group g} x[b, k]                 (fp32, [B, K // 256])
    y[b, n]    = sum_g (
                     dot_f32(x[b, g], bf16(q_s[n, g])) * w_scale[g, 0, n]
                     + r[b, g] * w_zp_scaled[g, 0, n]
                 )

Every Muse Glimmer 1.5 K dimension is a multiple of 256 (one TPU v6e MXU tile),
so each group of 256 maps 1-to-1 to a single MXU K-step with zero padding waste.
"""

from __future__ import annotations

from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
    get_device_vmem_limit,
)
from vllm_torchtpu.kernels.quantized_matmul.util import next_multiple, unfold_args

GROUP_SIZE = 256
MXU_SIZE = 256


class FractionalQ4TunedConfig(NamedTuple):
    batch_block_size: int
    out_block_size: int
    in_block_size: int
    n_lane_multiplier: int = 1
    cast_rhs_to_int8: bool = True


# Default v6e-1 tuned configs keyed by (n_batch_bucket, n_out, n_in, mode).
# Updated by bench_w4a8_kernel.py autotuner on live TPU v6e-1 hardware.
DEFAULT_V6E_TUNED_CONFIGS: dict[tuple[int, int, int, str], FractionalQ4TunedConfig] = {}


def select_tuned_config(
    n_batch: int,
    n_out: int,
    n_in: int,
    mode: str = "w4a8",
) -> FractionalQ4TunedConfig:
    """Pick tuned (batch_block, out_block, in_block, n_lane_mult) for TPU v6e-1."""
    # Exact or nearest-power-of-2 batch bucket lookup.
    b_bucket = 1 << (max(1, n_batch) - 1).bit_length()
    key = (b_bucket, n_out, n_in, mode)
    if key in DEFAULT_V6E_TUNED_CONFIGS:
        return DEFAULT_V6E_TUNED_CONFIGS[key]

    # Heuristic defaults tailored to TPU v6e-1 (128 MiB VMEM, 256x256 MXU,
    # 1,600 GB/s HBM, group_size=256).
    if n_batch <= 8:
        batch_block = 8
        out_block = 512 if n_out >= 512 else 256
        in_block = n_in if n_in <= 6656 else 3328
        lane_mult = 2 if out_block >= 512 else 1
    elif n_batch <= 32:
        batch_block = next_multiple(n_batch, 8)
        out_block = 512 if n_out >= 512 else 256
        in_block = n_in if n_in <= 6656 else 3328
        lane_mult = 2 if out_block >= 512 else 1
    elif n_batch <= 128:
        batch_block = next_multiple(n_batch, 16)
        out_block = 512 if n_out >= 512 else 256
        in_block = 2048 if n_in >= 2048 else n_in
        lane_mult = 2 if out_block >= 512 else 1
    elif n_batch <= 512:
        batch_block = 256
        out_block = 512 if n_out >= 512 else 256
        in_block = 1024 if n_in >= 1024 else n_in
        lane_mult = 2 if out_block >= 512 else 1
    else:
        batch_block = 512
        out_block = 512 if n_out >= 512 else 256
        in_block = 1024 if n_in >= 1024 else n_in
        lane_mult = 2 if out_block >= 512 else 1

    # Ensure in_block divides n_in and is a multiple of GROUP_SIZE (256).
    in_block = max(GROUP_SIZE, (in_block // GROUP_SIZE) * GROUP_SIZE)
    while in_block > GROUP_SIZE and (n_in % in_block != 0):
        in_block -= GROUP_SIZE
    if n_in % in_block != 0:
        in_block = GROUP_SIZE

    return FractionalQ4TunedConfig(
        batch_block_size=batch_block,
        out_block_size=out_block,
        in_block_size=in_block,
        n_lane_multiplier=lane_mult,
        cast_rhs_to_int8=True,
    )


def unpack_uint4_to_signed_int4_jax(weight_packed: jax.Array) -> jax.Array:
    """Unpack HF uint8 [N, K // 2] (low nibble = even col, q in [0..15])
    to native signed jnp.int4 [N, K] with q_s = q - 8 in [-8..7]."""
    assert weight_packed.dtype == jnp.uint8
    n_out, half_k = weight_packed.shape
    q_even = (weight_packed & jnp.uint8(0x0F)).astype(jnp.int8) - jnp.int8(8)
    q_odd = (weight_packed >> jnp.uint8(4)).astype(jnp.int8) - jnp.int8(8)
    q_s = jnp.stack([q_even, q_odd], axis=-1).reshape(n_out, half_k * 2)
    return q_s.astype(jnp.int4)


def bitcast_packed_int4_to_jnp_int4(w_packed_u8: jax.Array) -> jax.Array:
    """Zero-copy view of packed signed-int4 uint8 [N, K // 2] as jnp.int4 [N, K].

    Assumes each uint8 byte holds two 4-bit two's-complement signed int4 values:
      low nibble  (bits 0..3) = col 2*j
      high nibble (bits 4..7) = col 2*j + 1
    which matches little-endian XLA bitcast_convert_type(uint8 -> int4).
    """
    n_out, half_k = w_packed_u8.shape
    return jax.lax.bitcast_convert_type(w_packed_u8, jnp.int4).reshape(
        n_out, half_k * 2
    )


def quantize_activations_w4a8(
    x: jax.Array,  # [M, K] bf16/fp32
    group_size: int = GROUP_SIZE,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Dynamic per-token symmetric INT8 quantization + per-group int8 row sums.

    Matches Meta Muse Glimmer 1.5 qat_quantization_spec.json:
      scale = fp16(max(amax / 127.0, 2^-24))
      x_q   = clip(rtne(x / scale), -127, 127)
    Returns:
      x_q:      int8  [M, K]
      x_scale:  fp32  [M, 1]
      x_gsum:   fp32  [M, K // group_size]
    """
    m, k = x.shape
    x_f32 = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True)
    x_scale = (
        jnp.maximum(amax / 127.0, jnp.float32(2.0**-24))
        .astype(jnp.float16)
        .astype(jnp.float32)
    )
    x_q = jnp.clip(jnp.rint(x_f32 / x_scale), -127.0, 127.0).astype(jnp.int8)
    x_gsum = jnp.sum(
        x_q.reshape(m, k // group_size, group_size).astype(jnp.int32),
        axis=-1,
    ).astype(jnp.float32)
    return x_q, x_scale, x_gsum


def fractional_q4_matmul_ref(
    x: jax.Array,  # [M, K] bf16
    w_q: jax.Array,  # [N, K] int4 (q_s = q - 8)
    w_scale: jax.Array,  # [K // 256, 1, N] fp32/bf16
    w_zp_scaled: jax.Array,  # [K // 256, 1, N] fp32/bf16 = (offset + 8) * scale
    *,
    quantize_activation: bool = True,
    group_size: int = GROUP_SIZE,
) -> jax.Array:
    """Pure JAX reference implementing exact fractional_q4 W4A8 / W4A16 math."""
    m, k = x.shape
    n_out = w_q.shape[0]
    n_groups = k // group_size

    w_deq = (
        w_q.astype(jnp.float32).reshape(n_out, n_groups, group_size)
        * w_scale[:, 0, :].T[:, :, None].astype(jnp.float32)
        + w_zp_scaled[:, 0, :].T[:, :, None].astype(jnp.float32)
    ).reshape(n_out, k)

    if quantize_activation:
        x_q, x_scale, _ = quantize_activations_w4a8(x, group_size=group_size)
        x_eff = x_q.astype(jnp.float32) * x_scale
    else:
        x_eff = x.astype(jnp.float32)

    out = jnp.matmul(x_eff, w_deq.T, preferred_element_type=jnp.float32)
    return out.astype(x.dtype)


def _compute_vmem_limit(
    n_batch_blocks: int,
    n_out_blocks: int,
    n_in_blocks: int,
    batch_block: int,
    out_block: int,
    in_block: int,
    steps_k: int,
    x_bits: int,
    scale_bits: int,
    out_bits: int,
) -> int:
    # Input / output tile sizes in bits.
    x_bits_tile = batch_block * in_block * x_bits
    x_gsum_bits = batch_block * max(steps_k, 128) * 32
    x_scale_bits = batch_block * 128 * 32
    w_q_bits = out_block * in_block * 4
    w_s_bits = steps_k * out_block * scale_bits
    out_bits_tile = batch_block * out_block * out_bits
    acc_bits_tile = batch_block * out_block * 32

    total_bits = (
        x_bits_tile
        + x_gsum_bits
        + x_scale_bits
        + w_q_bits
        + 2 * w_s_bits
        + out_bits_tile
    ) * 2
    if n_batch_blocks > 1 or n_in_blocks > 1:
        total_bits += x_bits_tile + x_gsum_bits
    if n_out_blocks > 1 or n_in_blocks > 1:
        total_bits += w_q_bits + 2 * w_s_bits
    if n_batch_blocks > 1 or n_out_blocks > 1:
        total_bits += out_bits_tile
    if n_in_blocks > 1:
        total_bits += acc_bits_tile * 2

    # Keep a generous floor and cap at device VMEM limit (96 MiB on v6e).
    limit = max(16 * 1024 * 1024, (total_bits // 8) + 8 * 1024 * 1024)
    return min(limit, get_device_vmem_limit())


@jax.jit(
    static_argnames=[
        "group_size",
        "tuned_config",
    ]
)
def fractional_q4_matmul_w4a8(
    x: jax.Array,  # [M, K] bf16
    w_q: jax.Array,  # [N, K] int4 (signed q - 8)
    w_scale: jax.Array,  # [K // 256, 1, N] fp32 or bf16
    w_zp_scaled: jax.Array,  # [K // 256, 1, N] fp32 or bf16 = (offset + 8) * scale
    *,
    group_size: int = GROUP_SIZE,
    tuned_config: FractionalQ4TunedConfig | None = None,
) -> jax.Array:
    """Pallas TPU W4A8 kernel for fractional_q4 with pre-quantized INT8 activations.

    Performs per-token symmetric INT8 quantization + group sum ONCE before the
    Pallas grid, avoiding redundant activation quantization across output tiles.
    """
    orig_m, orig_k = x.shape
    orig_n, w_k = w_q.shape
    assert w_k == orig_k, f"K mismatch: x={x.shape}, w_q={w_q.shape}"
    assert orig_k % group_size == 0, f"K={orig_k} must divide group_size={group_size}"
    n_groups = orig_k // group_size
    assert w_scale.shape == (n_groups, 1, orig_n), w_scale.shape
    assert w_zp_scaled.shape == (n_groups, 1, orig_n), w_zp_scaled.shape

    if tuned_config is None:
        tuned_config = select_tuned_config(orig_m, orig_n, orig_k, mode="w4a8")

    batch_block = tuned_config.batch_block_size
    out_block = tuned_config.out_block_size
    in_block = tuned_config.in_block_size
    lane_mult = tuned_config.n_lane_multiplier
    cast_rhs_to_int8 = tuned_config.cast_rhs_to_int8

    assert in_block % group_size == 0
    assert orig_k % in_block == 0
    steps_k = in_block // group_size
    compute_tile_n = MXU_SIZE * lane_mult
    assert out_block % compute_tile_n == 0
    steps_n = out_block // compute_tile_n

    # 1. Quantize activations ONCE per token and compute per-group sums.
    x_q, x_scale, x_gsum = quantize_activations_w4a8(x, group_size=group_size)

    # Pad M and N to block multiples.
    padded_m = next_multiple(orig_m, batch_block)
    if orig_m < padded_m:
        pad_m = padded_m - orig_m
        x_q = jnp.pad(x_q, ((0, pad_m), (0, 0)))
        x_scale = jnp.pad(x_scale, ((0, pad_m), (0, 0)))
        x_gsum = jnp.pad(x_gsum, ((0, pad_m), (0, 0)))

    padded_n = next_multiple(orig_n, out_block)
    if orig_n < padded_n:
        pad_n = padded_n - orig_n
        w_q = jnp.pad(w_q, ((0, pad_n), (0, 0)))
        w_scale = jnp.pad(w_scale, ((0, 0), (0, 0), (0, pad_n)))
        w_zp_scaled = jnp.pad(w_zp_scaled, ((0, 0), (0, 0), (0, pad_n)))

    # Reshape x_scale [padded_m, 1] -> [padded_m, 128] or keep in SMEM/VMEM.
    # TPU Pallas requires trailing dim >= 128 for VMEM BlockSpecs of 2D tensors,
    # or we replicate/pad trailing dim to 128.
    # For x_gsum [padded_m, n_groups] -> reshape per in_block:
    # [n_in_blocks, padded_m, steps_k] -> pad last dim to 128 for clean DMA.
    n_batch_blocks = padded_m // batch_block
    n_out_blocks = padded_n // out_block
    n_in_blocks = orig_k // in_block

    x_gsum_blk = x_gsum.reshape(padded_m, n_in_blocks, steps_k).transpose(1, 0, 2)
    gsum_pad = next_multiple(steps_k, 128) - steps_k
    if gsum_pad > 0:
        x_gsum_blk = jnp.pad(x_gsum_blk, ((0, 0), (0, 0), (0, gsum_pad)))
    gsum_stride = steps_k + gsum_pad

    x_scale_padded = jnp.broadcast_to(x_scale, (padded_m, 128))

    w_scale_f32 = w_scale.astype(jnp.float32) if w_scale.dtype != jnp.float32 else w_scale
    w_zp_f32 = (
        w_zp_scaled.astype(jnp.float32)
        if w_zp_scaled.dtype != jnp.float32
        else w_zp_scaled
    )

    vmem_limit_bytes = _compute_vmem_limit(
        n_batch_blocks=n_batch_blocks,
        n_out_blocks=n_out_blocks,
        n_in_blocks=n_in_blocks,
        batch_block=batch_block,
        out_block=out_block,
        in_block=in_block,
        steps_k=steps_k,
        x_bits=8,
        scale_bits=32,
        out_bits=16 if x.dtype == jnp.bfloat16 else 32,
    )

    def kernel_body(
        lhs_q_ref,
        lhs_gsum_ref,
        lhs_scale_ref,
        rhs_q_ref,
        w_scales_ref,
        w_zp_ref,
        out_ref,
        acc_scratch,
    ):
        pid_k = pl.program_id(2)
        is_first_step = pid_k == 0
        is_last_step = pid_k == (n_in_blocks - 1)

        def accum(first: bool, last: bool):
            accumulators = cast(list[jax.Array], [None] * steps_n)
            gsum_tile = lhs_gsum_ref[0, :, :]  # [batch_block, gsum_stride]

            for i in range(steps_k):
                k_start = i * group_size
                k_end = (i + 1) * group_size
                lhs_sub = lhs_q_ref[:, k_start:k_end]  # int8 [B_blk, 256]
                rhs_sub_full = rhs_q_ref[:, k_start:k_end]  # int4 [N_blk, 256]
                if cast_rhs_to_int8:
                    rhs_sub_full = rhs_sub_full.astype(jnp.int8)

                w_s_full = w_scales_ref[i, :, :]  # fp32 [1, N_blk]
                w_z_full = w_zp_ref[i, :, :]  # fp32 [1, N_blk]
                gsum_col = gsum_tile[:, i : i + 1]  # fp32 [B_blk, 1]

                for j in range(steps_n):
                    n_start = j * compute_tile_n
                    n_end = (j + 1) * compute_tile_n
                    rhs_slice = rhs_sub_full[n_start:n_end, :]
                    dot_res = jax.lax.dot_general(
                        lhs_sub,
                        rhs_slice,
                        dimension_numbers=(((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.int32,
                    ).astype(jnp.float32)

                    w_s_slice = w_s_full[:, n_start:n_end]
                    w_z_slice = w_z_full[:, n_start:n_end]
                    res = dot_res * w_s_slice + gsum_col * w_z_slice
                    if i == 0:
                        accumulators[j] = res
                    else:
                        accumulators[j] = accumulators[j] + res

            acc_block = (
                accumulators[0]
                if steps_n == 1
                else jnp.concatenate(accumulators, axis=1)
            )

            if not first:
                acc_block = acc_block + acc_scratch[...]

            if last:
                x_s = lhs_scale_ref[:, 0:1]  # [B_blk, 1]
                out_ref[...] = (acc_block * x_s).astype(out_ref.dtype)
            else:
                acc_scratch[...] = acc_block

        unfold_args((is_first_step, is_last_step), (), accum)

    pallas_fn = pl.pallas_call(
        kernel_body,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(
                    (batch_block, in_block),
                    lambda b, o, i: (b, i),
                    memory_space=pltpu.VMEM,
                ),  # x_q
                pl.BlockSpec(
                    (1, batch_block, gsum_stride),
                    lambda b, o, i: (i, b, 0),
                    memory_space=pltpu.VMEM,
                ),  # x_gsum_blk
                pl.BlockSpec(
                    (batch_block, 128),
                    lambda b, o, i: (b, 0),
                    memory_space=pltpu.VMEM,
                ),  # x_scale_padded
                pl.BlockSpec(
                    (out_block, in_block),
                    lambda b, o, i: (o, i),
                    memory_space=pltpu.VMEM,
                ),  # w_q
                pl.BlockSpec(
                    (steps_k, 1, out_block),
                    lambda b, o, i: (i, 0, o),
                    memory_space=pltpu.VMEM,
                ),  # w_scale
                pl.BlockSpec(
                    (steps_k, 1, out_block),
                    lambda b, o, i: (i, 0, o),
                    memory_space=pltpu.VMEM,
                ),  # w_zp_scaled
            ],
            out_specs=pl.BlockSpec(
                (batch_block, out_block),
                lambda b, o, i: (b, o),
                memory_space=pltpu.VMEM,
            ),
            scratch_shapes=[
                pltpu.VMEM((batch_block, out_block), jnp.float32),
            ],
            grid=(n_batch_blocks, n_out_blocks, n_in_blocks),
        ),
        out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )

    with jax.named_scope(
        f"fractional_q4_w4a8_{batch_block}_{out_block}_{in_block}_m{lane_mult}"
    ):
        out = pallas_fn(
            x_q,
            x_gsum_blk,
            x_scale_padded,
            w_q,
            w_scale_f32,
            w_zp_f32,
        )

    return out[:orig_m, :orig_n]


@jax.jit(
    static_argnames=[
        "group_size",
        "tuned_config",
    ]
)
def fractional_q4_matmul_w4a16(
    x: jax.Array,  # [M, K] bf16
    w_q: jax.Array,  # [N, K] int4 (signed q - 8)
    w_scale: jax.Array,  # [K // 256, 1, N] fp32 or bf16
    w_zp_scaled: jax.Array,  # [K // 256, 1, N] fp32 or bf16 = (offset + 8) * scale
    *,
    group_size: int = GROUP_SIZE,
    tuned_config: FractionalQ4TunedConfig | None = None,
) -> jax.Array:
    """Pallas TPU W4A16 kernel for fractional_q4 (BF16 activations, e.g. DFlash2 drafter)."""
    orig_m, orig_k = x.shape
    orig_n, w_k = w_q.shape
    assert w_k == orig_k
    assert orig_k % group_size == 0
    n_groups = orig_k // group_size

    if tuned_config is None:
        tuned_config = select_tuned_config(orig_m, orig_n, orig_k, mode="w4a16")

    batch_block = tuned_config.batch_block_size
    out_block = tuned_config.out_block_size
    in_block = tuned_config.in_block_size
    lane_mult = tuned_config.n_lane_multiplier

    steps_k = in_block // group_size
    compute_tile_n = MXU_SIZE * lane_mult
    steps_n = out_block // compute_tile_n

    x_bf16 = x.astype(jnp.bfloat16)
    x_gsum = jnp.sum(
        x_bf16.reshape(orig_m, n_groups, group_size).astype(jnp.float32),
        axis=-1,
    )

    padded_m = next_multiple(orig_m, batch_block)
    if orig_m < padded_m:
        pad_m = padded_m - orig_m
        x_bf16 = jnp.pad(x_bf16, ((0, pad_m), (0, 0)))
        x_gsum = jnp.pad(x_gsum, ((0, pad_m), (0, 0)))

    padded_n = next_multiple(orig_n, out_block)
    if orig_n < padded_n:
        pad_n = padded_n - orig_n
        w_q = jnp.pad(w_q, ((0, pad_n), (0, 0)))
        w_scale = jnp.pad(w_scale, ((0, 0), (0, 0), (0, pad_n)))
        w_zp_scaled = jnp.pad(w_zp_scaled, ((0, 0), (0, 0), (0, pad_n)))

    n_batch_blocks = padded_m // batch_block
    n_out_blocks = padded_n // out_block
    n_in_blocks = orig_k // in_block

    x_gsum_blk = x_gsum.reshape(padded_m, n_in_blocks, steps_k).transpose(1, 0, 2)
    gsum_pad = next_multiple(steps_k, 128) - steps_k
    if gsum_pad > 0:
        x_gsum_blk = jnp.pad(x_gsum_blk, ((0, 0), (0, 0), (0, gsum_pad)))
    gsum_stride = steps_k + gsum_pad

    w_scale_f32 = w_scale.astype(jnp.float32) if w_scale.dtype != jnp.float32 else w_scale
    w_zp_f32 = (
        w_zp_scaled.astype(jnp.float32)
        if w_zp_scaled.dtype != jnp.float32
        else w_zp_scaled
    )

    vmem_limit_bytes = _compute_vmem_limit(
        n_batch_blocks=n_batch_blocks,
        n_out_blocks=n_out_blocks,
        n_in_blocks=n_in_blocks,
        batch_block=batch_block,
        out_block=out_block,
        in_block=in_block,
        steps_k=steps_k,
        x_bits=16,
        scale_bits=32,
        out_bits=16,
    )

    def kernel_body(
        lhs_ref,
        lhs_gsum_ref,
        rhs_q_ref,
        w_scales_ref,
        w_zp_ref,
        out_ref,
        acc_scratch,
    ):
        pid_k = pl.program_id(2)
        is_first_step = pid_k == 0
        is_last_step = pid_k == (n_in_blocks - 1)

        def accum(first: bool, last: bool):
            accumulators = cast(list[jax.Array], [None] * steps_n)
            gsum_tile = lhs_gsum_ref[0, :, :]

            for i in range(steps_k):
                k_start = i * group_size
                k_end = (i + 1) * group_size
                lhs_sub = lhs_ref[:, k_start:k_end]  # bf16 [B_blk, 256]
                rhs_sub_full = rhs_q_ref[:, k_start:k_end].astype(jnp.bfloat16)
                w_s_full = w_scales_ref[i, :, :]
                w_z_full = w_zp_ref[i, :, :]
                gsum_col = gsum_tile[:, i : i + 1]

                for j in range(steps_n):
                    n_start = j * compute_tile_n
                    n_end = (j + 1) * compute_tile_n
                    rhs_slice = rhs_sub_full[n_start:n_end, :]
                    dot_res = jax.lax.dot_general(
                        lhs_sub,
                        rhs_slice,
                        dimension_numbers=(((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    res = (
                        dot_res * w_s_full[:, n_start:n_end]
                        + gsum_col * w_z_full[:, n_start:n_end]
                    )
                    if i == 0:
                        accumulators[j] = res
                    else:
                        accumulators[j] = accumulators[j] + res

            acc_block = (
                accumulators[0]
                if steps_n == 1
                else jnp.concatenate(accumulators, axis=1)
            )
            if not first:
                acc_block = acc_block + acc_scratch[...]
            if last:
                out_ref[...] = acc_block.astype(out_ref.dtype)
            else:
                acc_scratch[...] = acc_block

        unfold_args((is_first_step, is_last_step), (), accum)

    pallas_fn = pl.pallas_call(
        kernel_body,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(
                    (batch_block, in_block),
                    lambda b, o, i: (b, i),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (1, batch_block, gsum_stride),
                    lambda b, o, i: (i, b, 0),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (out_block, in_block),
                    lambda b, o, i: (o, i),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (steps_k, 1, out_block),
                    lambda b, o, i: (i, 0, o),
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (steps_k, 1, out_block),
                    lambda b, o, i: (i, 0, o),
                    memory_space=pltpu.VMEM,
                ),
            ],
            out_specs=pl.BlockSpec(
                (batch_block, out_block),
                lambda b, o, i: (b, o),
                memory_space=pltpu.VMEM,
            ),
            scratch_shapes=[
                pltpu.VMEM((batch_block, out_block), jnp.float32),
            ],
            grid=(n_batch_blocks, n_out_blocks, n_in_blocks),
        ),
        out_shape=jax.ShapeDtypeStruct((padded_m, padded_n), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )

    with jax.named_scope(
        f"fractional_q4_w4a16_{batch_block}_{out_block}_{in_block}_m{lane_mult}"
    ):
        out = pallas_fn(
            x_bf16,
            x_gsum_blk,
            w_q,
            w_scale_f32,
            w_zp_f32,
        )

    return out[:orig_m, :orig_n]


def fractional_q4_matmul_packed_u8(
    x: jax.Array,  # [M, K] bf16
    w_packed_u8: jax.Array,  # [N, K // 2] uint8 (packed signed int4)
    w_scale: jax.Array,  # [K // 256, 1, N] fp32
    w_zp_scaled: jax.Array,  # [K // 256, 1, N] fp32
    quantize_activation: bool = True,
) -> jax.Array:
    """Entry point accepting uint8-packed signed int4 weights from PyTorch/TorchTPU."""
    w_q = bitcast_packed_int4_to_jnp_int4(w_packed_u8)
    if quantize_activation:
        return fractional_q4_matmul_w4a8(x, w_q, w_scale, w_zp_scaled)
    return fractional_q4_matmul_w4a16(x, w_q, w_scale, w_zp_scaled)
