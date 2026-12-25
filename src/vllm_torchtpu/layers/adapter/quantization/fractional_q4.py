# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vllm-tpu contributors
"""TPU quantization support for Meta Muse Glimmer 1.5 fractional_q4 checkpoints.

Handles:
  1. Language model linears & lm_head: fractional_q4 (uint4 gs=256 + fp16 scale
     + fp16 fractional offset), executed via Pallas W4A8 INT8 MXU kernel.
  2. Language model embed_tokens: packed uint4 in HBM (saving ~2.0 GB HBM),
     dequantized on-the-fly for gathered token rows.
  3. DFlash2 drafter linears: fractional_q4 (uint4 gs=256), executed in W4A16
     (BF16 activations) matching Meta's QAT drafter spec (or W4A8 if configured).
  4. Vision encoder (PTQ mixed int4_affine gs=32 + int8_symmetric gs=32):
     loads both schemes cleanly (including stacked qkv_proj where q/k are int4
     affine and v is int8 symmetric) and dequantizes to BF16 at load time.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from threading import Lock
from typing import Any, cast

import jax
import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.tpu import pallas
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs

from vllm_torchtpu.kernels.quantized_matmul.fractional_q4_kernel import (
    GROUP_SIZE,
    SWIGLU_PAIR_HALF_BN,
    default_groups_per_step,
    fractional_q4_matmul_packed,
    fractional_q4_matmul_w4a8_swiglu,
    fractional_q4_mlp_w4a8_prefill,
)
from vllm_torchtpu.layers.adapter.quantization.configs import (
    VllmQuantConfig,
    VllmQuantLinearConfig,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

logger = init_logger(__name__)

FRACTIONAL_Q4_NAME = "fractional_q4"

_UNQUANTIZED_SUBSTRINGS = (
    "attention_conv",
    "mlp_conv",
    "candidate_selector",
    "vision_adapter",
    "vision_projection",
    "patch_embedder",
    "conv1_linear",
)

# ---------------------------------------------------------------------------
# TorchTPU <-> Pallas JAX op bridge
# ---------------------------------------------------------------------------

_fq4_w4a8_op: Callable | None = None
_fq4_w4a16_op: Callable | None = None
_fq4_w4a8_swiglu_op: Callable | None = None
_fq4_w4a8_mlp_prefill_op: Callable | None = None
_fq4_op_lock = Lock()


def _fq4_w4a8_jax(
    x: jax.Array,
    w_pack_i8: jax.Array,
    w_scale: jax.Array,
    w_zp_scaled: jax.Array,
) -> jax.Array:
    return fractional_q4_matmul_packed(
        x, w_pack_i8, w_scale, w_zp_scaled, quantize_activation=True
    )


def _fq4_w4a8_swiglu_jax(
    x: jax.Array,
    w_pack_i8: jax.Array,
    w_scale: jax.Array,
    w_zp_scaled: jax.Array,
) -> jax.Array:
    return fractional_q4_matmul_w4a8_swiglu(x, w_pack_i8, w_scale, w_zp_scaled)


def _fq4_w4a16_jax(
    x: jax.Array,
    w_pack_i8: jax.Array,
    w_scale: jax.Array,
    w_zp_scaled: jax.Array,
) -> jax.Array:
    return fractional_q4_matmul_packed(
        x, w_pack_i8, w_scale, w_zp_scaled, quantize_activation=False
    )


def _fq4_w4a8_mlp_prefill_jax(
    x: jax.Array,
    w_gu_pack: jax.Array,
    w_gu_scale: jax.Array,
    w_gu_zp: jax.Array,
    w_dn_pack: jax.Array,
    w_dn_scale: jax.Array,
    w_dn_zp: jax.Array,
) -> jax.Array:
    return fractional_q4_mlp_w4a8_prefill(
        x, w_gu_pack, w_gu_scale, w_gu_zp, w_dn_pack, w_dn_scale, w_dn_zp
    )


def _ensure_fq4_ops() -> None:
    """Register W4A8, fused SwiGLU W4A8, chunked prefill MLP, and W4A16 ops outside Dynamo."""
    global _fq4_w4a8_op, _fq4_w4a16_op, _fq4_w4a8_swiglu_op, _fq4_w4a8_mlp_prefill_op
    if (
        _fq4_w4a8_op is not None
        and _fq4_w4a16_op is not None
        and _fq4_w4a8_swiglu_op is not None
        and _fq4_w4a8_mlp_prefill_op is not None
    ):
        return
    with _fq4_op_lock:
        if _fq4_w4a8_op is None:
            op = pallas.jax_op("pallas::fractional_q4_w4a8", _fq4_w4a8_jax)

            def _fake_w4a8(x, w_pack_i8, w_scale, w_zp_scaled):
                del w_scale, w_zp_scaled
                return torch.empty(
                    x.shape[0], w_pack_i8.shape[2], dtype=x.dtype, device=x.device
                )

            op.register_fake(_fake_w4a8)
            _fq4_w4a8_op = op
        if _fq4_w4a8_swiglu_op is None:
            op = pallas.jax_op(
                "pallas::fractional_q4_w4a8_swiglu", _fq4_w4a8_swiglu_jax
            )

            def _fake_w4a8_swiglu(x, w_pack_i8, w_scale, w_zp_scaled):
                del w_scale, w_zp_scaled
                return torch.empty(
                    x.shape[0], w_pack_i8.shape[2] // 2, dtype=x.dtype, device=x.device
                )

            op.register_fake(_fake_w4a8_swiglu)
            _fq4_w4a8_swiglu_op = op
        if _fq4_w4a8_mlp_prefill_op is None:
            op = pallas.jax_op(
                "pallas::fractional_q4_w4a8_mlp_prefill", _fq4_w4a8_mlp_prefill_jax
            )

            def _fake_w4a8_mlp_prefill(
                x, w_gu_pack, w_gu_scale, w_gu_zp, w_dn_pack, w_dn_scale, w_dn_zp
            ):
                del w_gu_pack, w_gu_scale, w_gu_zp, w_dn_scale, w_dn_zp
                return torch.empty(
                    x.shape[0], w_dn_pack.shape[2], dtype=x.dtype, device=x.device
                )

            op.register_fake(_fake_w4a8_mlp_prefill)
            _fq4_w4a8_mlp_prefill_op = op
        if _fq4_w4a16_op is None:
            op = pallas.jax_op("pallas::fractional_q4_w4a16", _fq4_w4a16_jax)

            def _fake_w4a16(x, w_pack_i8, w_scale, w_zp_scaled):
                del w_scale, w_zp_scaled
                return torch.empty(
                    x.shape[0], w_pack_i8.shape[2], dtype=x.dtype, device=x.device
                )

            op.register_fake(_fake_w4a16)
            _fq4_w4a16_op = op


def _get_fq4_mlp_prefill_op() -> Callable:
    op = _fq4_w4a8_mlp_prefill_op
    if op is None:
        _ensure_fq4_ops()
        op = _fq4_w4a8_mlp_prefill_op
    assert op is not None
    return op


def fractional_q4_fused_mlp_prefill(
    x: torch.Tensor,
    gate_up_layer: torch.nn.Module,
    down_layer: torch.nn.Module,
) -> torch.Tensor | None:
    """Run memory-bounded fused gate_up+SiLU*up+down_proj on large prefill buckets.

    Returns None when shapes or env flags do not qualify so callers fall back
    transparently to the standard decode/medium-batch path.
    """
    if os.environ.get("VLLM_TPU_FQ4_FUSED_MLP_PREFILL", "1") != "1":
        return None
    if os.environ.get("VLLM_TPU_FQ4_EXACT_PREFILL", "0") == "1":
        return None
    if not getattr(gate_up_layer, "_fq4_fused_swiglu", False):
        return None
    if getattr(down_layer, "tp_size", 1) != 1 or getattr(down_layer, "bias", None) is not None:
        return None
    if not (
        hasattr(gate_up_layer, "weight_packed")
        and hasattr(down_layer, "weight_packed")
    ):
        return None
    x_2d = x.reshape(-1, x.shape[-1])
    orig_m, orig_k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if orig_m < 4096 or (orig_m % 1024) != 0:
        return None
    n_half = int(gate_up_layer.weight_packed.shape[2]) // 2
    if (
        (n_half % (2 * SWIGLU_PAIR_HALF_BN)) != 0
        or ((n_half // 2) % GROUP_SIZE) != 0
        or int(down_layer.weight_packed.shape[2]) != orig_k
    ):
        return None
    out_2d = _get_fq4_mlp_prefill_op()(
        x_2d,
        gate_up_layer.weight_packed,
        gate_up_layer.weight_scale,
        gate_up_layer.weight_offset,
        down_layer.weight_packed,
        down_layer.weight_scale,
        down_layer.weight_offset,
    )
    return out_2d.reshape(x.shape)


def _get_fq4_swiglu_op() -> Callable:
    op = _fq4_w4a8_swiglu_op
    if op is None:
        _ensure_fq4_ops()
        op = _fq4_w4a8_swiglu_op
    assert op is not None
    return op


def fractional_q4_linear_swiglu(
    x: torch.Tensor,
    w_pack_i8: torch.Tensor,
    w_scale: torch.Tensor,
    w_zp_scaled: torch.Tensor,
) -> torch.Tensor:
    """Invoke fused W4A8 gate_up + SiLU*up Pallas op returning [..., N // 2]."""
    n_half = w_pack_i8.shape[2] // 2
    orig_shape = (*x.shape[:-1], n_half)
    x_2d = x.reshape(-1, x.shape[-1])
    out_2d = _get_fq4_swiglu_op()(x_2d, w_pack_i8, w_scale, w_zp_scaled)
    return out_2d.reshape(orig_shape)


def _pair_swiglu_last_dim(t: torch.Tensor, half_bn: int) -> torch.Tensor:
    """Interleave [gate, up] along last dim into tiles of [gate_tile, up_tile] (each half_bn)."""
    n_total = t.shape[-1]
    n_half = n_total // 2
    n_tiles = n_half // half_bn
    prefix = t.shape[:-1]
    return (
        t.reshape(*prefix, 2, n_tiles, half_bn)
        .permute(*range(len(prefix)), len(prefix) + 1, len(prefix), len(prefix) + 2)
        .reshape(*prefix, n_total)
        .contiguous()
    )


def _get_fq4_op(quantize_activation: bool) -> Callable:
    op = _fq4_w4a8_op if quantize_activation else _fq4_w4a16_op
    if op is None:
        _ensure_fq4_ops()
        op = _fq4_w4a8_op if quantize_activation else _fq4_w4a16_op
    assert op is not None
    return op


def fractional_q4_linear(
    x: torch.Tensor,
    w_pack_i8: torch.Tensor,
    w_scale: torch.Tensor,
    w_zp_scaled: torch.Tensor,
    *,
    quantize_activation: bool = True,
    orig_n: int | None = None,
) -> torch.Tensor:
    """Invoke Pallas TPU W4A8/W4A16 fractional_q4 linear.

    w_pack_i8: [G, 128, N_pad] int8 (K-major interleaved packed signed int4)
    w_scale:   [G, N_pad] bf16
    w_zp_scaled: [G, N_pad] bf16
    """
    n_pad = w_pack_i8.shape[2]
    n_out = orig_n if orig_n is not None else n_pad
    orig_shape = (*x.shape[:-1], n_out)
    x_2d = x.reshape(-1, x.shape[-1])
    out_2d = _get_fq4_op(quantize_activation)(x_2d, w_pack_i8, w_scale, w_zp_scaled)
    if n_out < n_pad:
        out_2d = out_2d[:, :n_out]
    return out_2d.reshape(orig_shape)


def _repack_hf_u8_to_kmajor_i8(
    weight_packed: torch.Tensor,
    pad_n_align: int = 128,
) -> tuple[torch.Tensor, int]:
    """Repack HF unsigned uint4 [N, K // 2] uint8 -> K-major interleaved [G, 128, N_pad] int8.

    Low nibble = signed q_s[g, 2*r], high nibble = signed q_s[g, 2*r + 1],
    where q_s = q - 8 in [-8, 7]. Because HF already packs (even, odd) nibbles
    per byte, subtracting 8 from both nibbles is simply `weight_packed ^ 0x88`.
    This exact interleaved layout feeds `pltpu.bitcast(w_p, jnp.int4)` directly.
    Pads N once at load time to a multiple of `pad_n_align` if needed.
    """
    n_out, half_k = weight_packed.shape
    k_in = half_k * 2
    n_groups = k_in // GROUP_SIZE

    packed_i8 = (
        torch.bitwise_xor(weight_packed, 0x88)
        .view(torch.int8)
        .reshape(n_out, n_groups, GROUP_SIZE // 2)
        .permute(1, 2, 0)
        .contiguous()
    )  # [G, 128, N]

    n_pad = ((n_out + pad_n_align - 1) // pad_n_align) * pad_n_align
    if n_pad > n_out:
        packed_i8 = F.pad(packed_i8, (0, n_pad - n_out), value=0).contiguous()
    return fresh_buffer(packed_i8), n_pad


def _prepare_scales_and_zp(
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    n_pad: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert [N, G] fp16 scale/offset directly to pre-packed 3D [g_tiles, g_blk_pad, N_pad] bf16.

    Pre-packing once at load time eliminates all 418 per-step reshape/pad/copy-done
    XLA ops (~1.0 ms/step on TPU v6e-1) because Pallas BlockSpec reads [1, g_blk_pad, bn]
    directly with zero runtime transformation.
    """
    n_out, n_groups = int(weight_scale.shape[0]), int(weight_scale.shape[1])
    scale_f32 = weight_scale.to(torch.float32)
    offset_f32 = weight_offset.to(torch.float32)
    zp_scaled_f32 = (offset_f32 + 8.0) * scale_f32
    w_scale_k = scale_f32.transpose(0, 1).contiguous().to(torch.bfloat16)
    w_zp_k = zp_scaled_f32.transpose(0, 1).contiguous().to(torch.bfloat16)
    if n_pad > n_out:
        w_scale_k = F.pad(w_scale_k, (0, n_pad - n_out), value=0.0).contiguous()
        w_zp_k = F.pad(w_zp_k, (0, n_pad - n_out), value=0.0).contiguous()

    g_blk = default_groups_per_step(n_groups)
    g_tiles = n_groups // g_blk
    g_blk_pad = ((g_blk + 7) // 8) * 8
    ws_3d = w_scale_k.reshape(g_tiles, g_blk, n_pad)
    wz_3d = w_zp_k.reshape(g_tiles, g_blk, n_pad)
    if g_blk_pad > g_blk:
        pad_g = g_blk_pad - g_blk
        ws_3d = F.pad(ws_3d, (0, 0, 0, pad_g), value=0.0).contiguous()
        wz_3d = F.pad(wz_3d, (0, 0, 0, pad_g), value=0.0).contiguous()
    return fresh_buffer(ws_3d), fresh_buffer(wz_3d)


# ---------------------------------------------------------------------------
# Linear method (language model W4A8 + drafter W4A16)
# ---------------------------------------------------------------------------


class VllmFractionalQ4LinearMethod(LinearMethodBase):
    """TPU fractional_q4 linear method for Muse Glimmer 1.5 text & DFlash2 drafter."""

    def __init__(
        self,
        quant_config: VllmFractionalQ4Config,
        linear_config: VllmQuantLinearConfig,
        *,
        quantize_activation: bool = True,
        fuse_swiglu: bool = False,
    ) -> None:
        self.quant_config = quant_config
        self.linear_config = linear_config
        self.group_size = quant_config.group_size
        self.quantize_activation = quantize_activation
        self.fuse_swiglu = fuse_swiglu

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size, params_dtype
        output_size_per_partition = sum(output_partition_sizes)
        if input_size_per_partition % self.group_size != 0:
            raise ValueError(
                f"fractional_q4 requires input_size_per_partition "
                f"({input_size_per_partition}) divisible by group_size ({self.group_size})."
            )

        weight_loader = extra_weight_attrs.get("weight_loader")
        num_groups = input_size_per_partition // self.group_size

        weight_packed = PackedvLLMParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=2,
            weight_loader=weight_loader,
        )
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition,
                num_groups,
                dtype=torch.float16,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        weight_offset = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition,
                num_groups,
                dtype=torch.float16,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _ensure_fq4_ops()
        orig_n = int(layer.weight_packed.shape[0])
        n_groups = (int(layer.weight_packed.shape[1]) * 2) // self.group_size
        w_pack_i8, n_pad = _repack_hf_u8_to_kmajor_i8(
            layer.weight_packed.data, pad_n_align=128
        )
        w_scale_k, w_zp_k = _prepare_scales_and_zp(
            layer.weight_scale.data, layer.weight_offset.data, n_pad=n_pad
        )
        can_fuse_swiglu = (
            self.fuse_swiglu
            and self.quantize_activation
            and orig_n == n_pad
            and orig_n % (2 * SWIGLU_PAIR_HALF_BN) == 0
            and n_groups in (8, 16, 26)
        )
        if can_fuse_swiglu:
            w_pack_i8 = fresh_buffer(
                _pair_swiglu_last_dim(w_pack_i8, SWIGLU_PAIR_HALF_BN)
            )
            w_scale_k = fresh_buffer(
                _pair_swiglu_last_dim(w_scale_k, SWIGLU_PAIR_HALF_BN)
            )
            w_zp_k = fresh_buffer(
                _pair_swiglu_last_dim(w_zp_k, SWIGLU_PAIR_HALF_BN)
            )
        layer._fq4_orig_n = orig_n
        layer._fq4_fused_swiglu = can_fuse_swiglu
        replace_parameter(
            layer, "weight_packed", Parameter(w_pack_i8, requires_grad=False)
        )
        replace_parameter(
            layer, "weight_scale", Parameter(w_scale_k, requires_grad=False)
        )
        replace_parameter(
            layer, "weight_offset", Parameter(w_zp_k, requires_grad=False)
        )
        if layer.weight_packed.device.type == "tpu":
            synchronize_tensors(
                [layer.weight_packed, layer.weight_scale, layer.weight_offset]
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "_fq4_fused_swiglu", False):
            out = fractional_q4_linear_swiglu(
                x,
                layer.weight_packed,
                layer.weight_scale,
                layer.weight_offset,
            )
            if bias is not None:
                out = out + bias
            return out
        out = fractional_q4_linear(
            x,
            layer.weight_packed,
            layer.weight_scale,
            layer.weight_offset,
            quantize_activation=self.quantize_activation,
            orig_n=getattr(layer, "_fq4_orig_n", None),
        )
        if bias is not None:
            out = out + bias
        return out


# ---------------------------------------------------------------------------
# Embedding & LM Head method (keeps embed_tokens + lm_head packed INT4 in HBM)
# ---------------------------------------------------------------------------


class VllmFractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Packed INT4 embedding lookup (embed_tokens) and W4A8 matmul (lm_head).

    Keeping both [202048, 6656] tables in packed 4-bit saves ~4.0 GB of TPU HBM
    and cuts single-stream decode lm_head DMA from 2.69 GB to 0.69 GB.
    """

    def __init__(
        self,
        quant_config: VllmFractionalQ4Config,
        *,
        is_lm_head: bool = False,
    ) -> None:
        self.quant_config = quant_config
        self.group_size = quant_config.group_size
        self.is_lm_head = is_lm_head

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size, params_dtype
        vocab_per_partition = sum(output_partition_sizes)
        num_groups = input_size_per_partition // self.group_size

        weight_packed = Parameter(
            torch.empty(
                vocab_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight_packed, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight_packed, extra_weight_attrs)

        weight_scale = Parameter(
            torch.empty(vocab_per_partition, num_groups, dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(weight_scale, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight_scale, extra_weight_attrs)

        weight_offset = Parameter(
            torch.empty(vocab_per_partition, num_groups, dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(weight_offset, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight_offset, extra_weight_attrs)

        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.is_lm_head:
            # Pad lm_head vocab N once to a 4096-aligned width (202048 -> 204800, +1.3%)
            # so Pallas uses bn=4096 with ZERO runtime weight padding!
            orig_n = int(layer.weight_packed.shape[0])
            w_pack_i8, n_pad = _repack_hf_u8_to_kmajor_i8(
                layer.weight_packed.data, pad_n_align=4096
            )
            w_scale_k, w_zp_k = _prepare_scales_and_zp(
                layer.weight_scale.data, layer.weight_offset.data, n_pad=n_pad
            )
            layer._fq4_orig_n = orig_n
            replace_parameter(
                layer, "weight_packed", Parameter(w_pack_i8, requires_grad=False)
            )
            replace_parameter(
                layer, "weight_scale", Parameter(w_scale_k, requires_grad=False)
            )
            replace_parameter(
                layer, "weight_offset", Parameter(w_zp_k, requires_grad=False)
            )
        else:
            # Keep [V, K/2] uint8 (unsigned q) + [V, G_pad] bf16 scale & offset.
            # Pad minor dim G (26) -> 128 once at load time so XLA never copies the
            # entire [202048, 26] table to row-major T(8,128) layout on every decode step!
            orig_g = int(layer.weight_scale.shape[1])
            g_pad = ((orig_g + 127) // 128) * 128
            layer._fq4_embed_orig_g = orig_g
            w_scale_bf16 = layer.weight_scale.data.to(torch.bfloat16)
            w_offset_bf16 = layer.weight_offset.data.to(torch.bfloat16)
            if g_pad > orig_g:
                w_scale_bf16 = F.pad(w_scale_bf16, (0, g_pad - orig_g), value=0.0).contiguous()
                w_offset_bf16 = F.pad(w_offset_bf16, (0, g_pad - orig_g), value=0.0).contiguous()
            replace_parameter(
                layer, "weight_scale", Parameter(fresh_buffer(w_scale_bf16), requires_grad=False)
            )
            replace_parameter(
                layer, "weight_offset", Parameter(fresh_buffer(w_offset_bf16), requires_grad=False)
            )
        if layer.weight_packed.device.type == "tpu":
            synchronize_tensors(
                [layer.weight_packed, layer.weight_scale, layer.weight_offset]
            )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        packed_rows = F.embedding(input_, layer.weight_packed)  # [..., K/2] uint8
        orig_g = getattr(layer, "_fq4_embed_orig_g", int(layer.weight_scale.shape[1]))
        scale_rows = F.embedding(input_, layer.weight_scale)[..., :orig_g]  # [..., G] bf16
        offset_rows = F.embedding(input_, layer.weight_offset)[..., :orig_g]  # [..., G] bf16

        q_even = (packed_rows & 0x0F).to(torch.float32)
        q_odd = (packed_rows >> 4).to(torch.float32)
        q = torch.stack([q_even, q_odd], dim=-1).reshape(
            *packed_rows.shape[:-1], -1, self.group_size
        )
        out = (q + offset_rows.to(torch.float32).unsqueeze(-1)) * scale_rows.to(
            torch.float32
        ).unsqueeze(-1)
        return out.reshape(*packed_rows.shape[:-1], -1).to(torch.bfloat16)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = fractional_q4_linear(
            x,
            layer.weight_packed,
            layer.weight_scale,
            layer.weight_offset,
            quantize_activation=True,
            orig_n=getattr(layer, "_fq4_orig_n", None),
        )
        if bias is not None:
            out = out + bias
        return out


# ---------------------------------------------------------------------------
# Vision Encoder PTQ method (int4_affine gs=32 + int8_symmetric gs=32)
# ---------------------------------------------------------------------------


class VllmFractionalQ4VisionLinearMethod(LinearMethodBase):
    """Loads Muse Glimmer 1.5 vision tower PTQ weights and dequantizes to BF16.

    Vision tower uses:
      - int4_affine (gs=32): q_proj, k_proj, o_proj (proj), c_fc (fc1)
          weight_packed [N, K/2] uint8, weight_scale [N, K/32] fp16, weight_min [N, K/32] fp16
      - int8_symmetric (gs=32): v_proj, c_proj (fc2)
          weight [N, K] int8, weight_scale [N, K/32] fp16

    Because vision_tower's QKVParallelLinear fuses (q, k, v) where q/k are int4
    and v is int8, this method registers a unified load path that dequantizes
    each incoming shard cleanly into a BF16 weight matrix at load time.
    """

    VISION_GROUP_SIZE = 32

    def __init__(self, is_qkv: bool = False, is_int8_only: bool = False) -> None:
        self.is_qkv = is_qkv
        self.is_int8_only = is_int8_only

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        out_n = sum(output_partition_sizes)
        gs = self.VISION_GROUP_SIZE
        num_groups = input_size_per_partition // gs
        weight_loader = extra_weight_attrs.get("weight_loader")

        # Always register BF16 output weight placeholder (populated in
        # process_weights_after_loading) or int8 weight for int8-only / v_proj.
        if self.is_int8_only:
            w = Parameter(
                torch.empty(out_n, input_size_per_partition, dtype=torch.int8),
                requires_grad=False,
            )
            set_weight_attrs(w, {"input_dim": 1, "output_dim": 0, "weight_loader": weight_loader})
            ws = GroupQuantScaleParameter(
                data=torch.empty(out_n, num_groups, dtype=torch.float16),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("weight", w)
            layer.register_parameter("weight_scale", ws)
        elif not self.is_qkv:
            wp = PackedvLLMParameter(
                data=torch.empty(out_n, input_size_per_partition // 2, dtype=torch.uint8),
                input_dim=1,
                output_dim=0,
                packed_dim=1,
                packed_factor=2,
                weight_loader=weight_loader,
            )
            ws = GroupQuantScaleParameter(
                data=torch.empty(out_n, num_groups, dtype=torch.float16),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            wm = GroupQuantScaleParameter(
                data=torch.empty(out_n, num_groups, dtype=torch.float16),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("weight_packed", wp)
            layer.register_parameter("weight_scale", ws)
            layer.register_parameter("weight_min", wm)
        else:
            # Stacked QKV: q/k arrive as weight_packed + weight_scale + weight_min,
            # v arrives as weight (int8) + weight_scale.
            wp = PackedvLLMParameter(
                data=torch.zeros(out_n, input_size_per_partition // 2, dtype=torch.uint8),
                input_dim=1,
                output_dim=0,
                packed_dim=1,
                packed_factor=2,
                weight_loader=weight_loader,
            )
            w_i8 = Parameter(
                torch.zeros(out_n, input_size_per_partition, dtype=torch.int8),
                requires_grad=False,
            )
            set_weight_attrs(w_i8, {"input_dim": 1, "output_dim": 0, "weight_loader": weight_loader})
            ws = GroupQuantScaleParameter(
                data=torch.zeros(out_n, num_groups, dtype=torch.float16),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            wm = GroupQuantScaleParameter(
                data=torch.zeros(out_n, num_groups, dtype=torch.float16),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("weight_packed", wp)
            layer.register_parameter("weight", w_i8)
            layer.register_parameter("weight_scale", ws)
            layer.register_parameter("weight_min", wm)

        layer._vision_out_sizes = list(output_partition_sizes)
        layer._vision_params_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        gs = self.VISION_GROUP_SIZE
        ws = layer.weight_scale.data.to(torch.float32)  # [N, K/32]
        n_out, n_groups = ws.shape
        k = n_groups * gs

        if self.is_int8_only:
            w_bf16 = (
                layer.weight.data.to(torch.float32).view(n_out, n_groups, gs)
                * ws.unsqueeze(-1)
            ).view(n_out, k).to(torch.bfloat16)
        elif not self.is_qkv:
            wp = layer.weight_packed.data
            q_even = (wp & 0x0F).to(torch.float32)
            q_odd = (wp >> 4).to(torch.float32)
            q = torch.stack([q_even, q_odd], dim=-1).view(n_out, n_groups, gs)
            wm = layer.weight_min.data.to(torch.float32)
            w_bf16 = (q * ws.unsqueeze(-1) + wm.unsqueeze(-1)).view(n_out, k).to(
                torch.bfloat16
            )
        else:
            q_sz, k_sz, v_sz = layer._vision_out_sizes
            qk_sz = q_sz + k_sz
            wp_qk = layer.weight_packed.data[:qk_sz]
            q_even = (wp_qk & 0x0F).to(torch.float32)
            q_odd = (wp_qk >> 4).to(torch.float32)
            q_qk = torch.stack([q_even, q_odd], dim=-1).view(qk_sz, n_groups, gs)
            w_qk = (
                q_qk * ws[:qk_sz].unsqueeze(-1)
                + layer.weight_min.data[:qk_sz].to(torch.float32).unsqueeze(-1)
            ).view(qk_sz, k)
            w_v = (
                layer.weight.data[qk_sz : qk_sz + v_sz].to(torch.float32).view(v_sz, n_groups, gs)
                * ws[qk_sz : qk_sz + v_sz].unsqueeze(-1)
            ).view(v_sz, k)
            w_bf16 = torch.cat([w_qk, w_v], dim=0).to(torch.bfloat16)

        for attr in ("weight_packed", "weight_scale", "weight_min"):
            if hasattr(layer, attr):
                delattr(layer, attr)
        replace_parameter(
            layer, "weight", Parameter(fresh_buffer(w_bf16), requires_grad=False)
        )
        if layer.weight.device.type == "tpu":
            synchronize_tensors([layer.weight])

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)


# ---------------------------------------------------------------------------
# QuantizationConfig
# ---------------------------------------------------------------------------


class VllmFractionalQ4Config(VllmQuantConfig, QuantizationConfig):
    """TPU QuantizationConfig for Meta's `fractional_q4` (INT4w/INT8a) format."""

    def __init__(
        self,
        bits: int = 4,
        group_size: int = GROUP_SIZE,
        is_drafter: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.is_drafter = bool(is_drafter)
        self.extra_kwargs = kwargs

    @classmethod
    def get_name(cls) -> str:
        return FRACTIONAL_Q4_NAME

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["packed_quant_config.json", "qat_quantization_spec.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> VllmFractionalQ4Config:
        bits = int(cls.get_from_keys_or(config, ["bits"], 4))
        group_size = int(cls.get_from_keys_or(config, ["group_size"], GROUP_SIZE))
        # Distinguish target vs drafter (target config includes vision_encoder).
        is_drafter = "vision_encoder" not in config
        return cls(bits=bits, group_size=group_size, is_drafter=is_drafter)

    def get_scaled_act_names(self) -> list[str]:
        return []

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if any(s in prefix for s in _UNQUANTIZED_SUBSTRINGS):
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None

        # Vision tower layers (mixed int4_affine + int8_symmetric PTQ).
        if "vision_encoder." in prefix or "vision_tower." in prefix:
            if isinstance(layer, LinearBase):
                if prefix.endswith(".qkv_proj"):
                    return VllmFractionalQ4VisionLinearMethod(is_qkv=True)
                if prefix.endswith(".c_proj") or prefix.endswith(".fc2") or prefix.endswith(".v_proj"):
                    return VllmFractionalQ4VisionLinearMethod(is_int8_only=True)
                return VllmFractionalQ4VisionLinearMethod()
            return None

        if isinstance(layer, ParallelLMHead):
            return VllmFractionalQ4EmbeddingMethod(self, is_lm_head=True)

        if isinstance(layer, VocabParallelEmbedding):
            return VllmFractionalQ4EmbeddingMethod(self, is_lm_head=False)

        if isinstance(layer, LinearBase):
            # Drafter defaults to W4A16 (per Meta QAT spec), overridable via env.
            drafter_w4a8 = os.environ.get("VLLM_TPU_FQ4_DRAFTER_W4A8", "0") == "1"
            target_w4a16 = os.environ.get("VLLM_TPU_FQ4_W4A16", "0") == "1"
            is_drafter_layer = (
                self.is_drafter
                or prefix == "fc"
                or prefix.endswith(".fc")
            )
            quantize_act = (
                drafter_w4a8 if is_drafter_layer else (not target_w4a16)
            )
            fuse_swiglu = (
                quantize_act
                and (not is_drafter_layer)
                and prefix.endswith(".gate_up_proj")
                and os.environ.get("VLLM_TPU_FQ4_FUSED_SWIGLU", "1") == "1"
            )
            return VllmFractionalQ4LinearMethod(
                self,
                self.get_linear_config(layer),
                quantize_activation=quantize_act,
                fuse_swiglu=fuse_swiglu,
            )

        return None
