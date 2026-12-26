# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vllm-tpu contributors
"""Per-token asymmetric INT4 Global KV paged attention kernel for Google TPU.

Stores 128-token pages for Global NoPE layers (``num_kv_heads=2``,
``head_dim=128``, ``page_size=128``) in a single 5D ``int16`` tensor of shape:

    (num_pages, page_size + 8, 1, 1, head_dim) = (num_pages, 136, 1, 1, 128)

Layout of each ``(136, 128)`` ``int16`` page (``34,816 B/page`` = ``272 B/tok/layer``
= ``3,536 B/tok`` across 13 Global layers — ``1.88x`` smaller than INT8):

* Rows ``0..127`` (token ``t``, lane ``d``): one ``uint16`` packing 4 unsigned
  4-bit quantized values ``[0..15]``:
    - bits ``0..3``:   ``q_k0[t, d]``
    - bits ``4..7``:   ``q_v0[t, d]``
    - bits ``8..11``:  ``q_k1[t, d]``
    - bits ``12..15``: ``q_v1[t, d]``
* Rows ``128..135`` (one ``(8, 128)`` TPU VREG tile, ``bf16`` bitcast to ``int16``):
  per-token scale and minimum across lanes ``t = 0..127``:
    - row ``128``: ``k0_scale[t]``, row ``129``: ``v0_scale[t]``
    - row ``130``: ``k1_scale[t]``, row ``131``: ``v1_scale[t]``
    - row ``132``: ``k0_min[t]``,   row ``133``: ``v0_min[t]``
    - row ``134``: ``k1_min[t]``,   row ``135``: ``v1_min[t]``

Uses algebraically exact factored asymmetric INT4 FlashAttention inside Pallas:

    Q @ K_hat^T = (Q @ q_k^T) * k_scale + sum(Q, dim=-1) * k_min
    P @ V_hat   = (P * v_scale) @ q_v   + sum(P * v_min, dim=-1)

Supports decode, chunked prefill, linear speculative verify, and single-pass
Tree-DFlash2 (1 KB SMEM ``uint32`` ancestor bitmask) in one kernel.
"""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

PAGE_SIZE = 128
META_ROWS = 8
PAGE_ROWS = PAGE_SIZE + META_ROWS  # 136 (multiple of 8 for TPU T(8, 128))
HEAD_DIM = 128
DEFAULT_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)


def get_int4_kv_cache_shape(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
) -> tuple[int, int, int, int, int]:
    """Return the 5D ``int16`` KV cache shape for packed asymmetric INT4."""
    if num_kv_heads != 2 or head_size != HEAD_DIM:
        raise ValueError(
            "int4_global_kv requires num_kv_heads=2, head_size=128; "
            f"got ({block_size}, {num_kv_heads}, {head_size})"
        )
    if block_size == 1:
        # Shape-probe call (e.g. attention.py reading trailing dims [2:]).
        return (num_blocks, 1, 1, 1, HEAD_DIM)
    if block_size != PAGE_SIZE:
        raise ValueError(
            "int4_global_kv requires block_size=128, num_kv_heads=2, "
            f"head_size=128; got ({block_size}, {num_kv_heads}, {head_size})"
        )
    return (num_blocks, PAGE_ROWS, 1, 1, HEAD_DIM)


def quantize_and_pack_int4_kv(
    keys: jax.Array,
    values: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Quantize ``keys, values [M, 2, 128]`` to packed INT4 data + co-located meta.

    Returns:
      new_packed: ``int16[M_pad, 128]`` where ``M_pad = max(128, ceil(M/128)*128)``
      new_meta:   ``int16[8, M_pad]`` (``bf16`` scales/mins bitcast to ``int16``)
    """
    m = keys.shape[0]
    m_pad = max(PAGE_SIZE, ((m + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE)

    kf = keys.astype(jnp.float32)
    vf = values.astype(jnp.float32)

    k_min = jnp.min(kf, axis=-1, keepdims=True)
    k_max = jnp.max(kf, axis=-1, keepdims=True)
    k_scale = jnp.maximum((k_max - k_min) / 15.0, 1e-6)
    q_k = jnp.clip(jnp.round((kf - k_min) / k_scale), 0.0, 15.0).astype(jnp.uint16)

    v_min = jnp.min(vf, axis=-1, keepdims=True)
    v_max = jnp.max(vf, axis=-1, keepdims=True)
    v_scale = jnp.maximum((v_max - v_min) / 15.0, 1e-6)
    q_v = jnp.clip(jnp.round((vf - v_min) / v_scale), 0.0, 15.0).astype(jnp.uint16)

    packed_u16 = (
        q_k[:, 0, :]
        | (q_v[:, 0, :] << jnp.uint16(4))
        | (q_k[:, 1, :] << jnp.uint16(8))
        | (q_v[:, 1, :] << jnp.uint16(12))
    )
    packed_i16 = lax.bitcast_convert_type(packed_u16, jnp.int16)

    meta_bf16 = jnp.stack(
        [
            k_scale[:, 0, 0].astype(jnp.bfloat16),
            v_scale[:, 0, 0].astype(jnp.bfloat16),
            k_scale[:, 1, 0].astype(jnp.bfloat16),
            v_scale[:, 1, 0].astype(jnp.bfloat16),
            k_min[:, 0, 0].astype(jnp.bfloat16),
            v_min[:, 0, 0].astype(jnp.bfloat16),
            k_min[:, 1, 0].astype(jnp.bfloat16),
            v_min[:, 1, 0].astype(jnp.bfloat16),
        ],
        axis=0,
    )  # [8, M]
    meta_i16 = lax.bitcast_convert_type(meta_bf16, jnp.int16)

    if m_pad > m:
        pad = m_pad - m
        packed_i16 = jnp.pad(packed_i16, ((0, pad), (0, 0)))
        meta_i16 = jnp.pad(meta_i16, ((0, 0), (0, pad)))

    return packed_i16, meta_i16


def _make_int4_global_rpa_kernel(
    *,
    num_q_heads: int,
    sm_scale: float,
    soft_cap: float | None,
    has_tree_mask: bool,
    skip_kv_update: bool,
    bq_prefill: int = 32,
    bkv_pages: int = 1,
    use_hbm_page_indices: bool = False,
    pages_per_seq_static: int = 0,
    enable_batch_verify: bool = False,
    bq_verify: int = 8,
):
    num_kv_heads = 2
    g = num_q_heads // num_kv_heads  # 16 for Muse Glimmer 1.5
    bkv_toks = bkv_pages * PAGE_SIZE
    mask_val_py = float(DEFAULT_MASK_VALUE)
    log2e_py = 1.4426950408889634
    sm_scale_py = float(sm_scale)
    sm_scale_log2e_py = float(sm_scale) * log2e_py
    soft_cap_py = float(soft_cap) if soft_cap is not None else None

    def _kernel_impl(
        # Scalar prefetched in SMEM
        kv_lens_ref,            # [max_reqs] int32
        page_indices_ref,       # [max_reqs * pages_per_seq] int32 (SMEM) or [max_reqs] last_phys_pages (HBM mode)
        cu_q_lens_ref,          # [max_reqs + 1] int32
        distribution_ref,       # [3] int32
        tree_bits_ref,          # [max_reqs * tree_size] int32 (or dummy [1])
        tree_depths_ref,        # [max_reqs * tree_size] int32 (or dummy [1])
        # HBM refs
        q_hbm_ref,              # [M_q_pad, 2, 16, 128] bf16
        new_packed_hbm_ref,     # [M_pad, 128] int16
        new_meta_hbm_ref,       # [8, M_pad] int16
        page_indices_hbm_ref,   # [max_reqs_pad * pages_per_seq] int32 (HBM) or None
        kv_cache_hbm_ref,       # [num_pages, 136, 128] int16 (aliased)
        # Outputs (HBM)
        o_hbm_ref,              # [M_q_pad, 32, 128] bf16
        updated_kv_hbm_ref,     # [num_pages, 136, 128] int16 (aliased with kv_cache_hbm_ref)
        # VMEM scratch
        page_x2_ref,            # [2, page_buf_pages * 136, 128] int16 (double-buffered read)
        upd_page_x2_ref,        # [2, 136, 128] int16 (double-buffered RMW page update)
        src_data_ref,           # [2, 128, 128] int16 (chunk0, chunk1 for update)
        src_meta_ref,           # [2, 8, 128] int16
        q_tile_ref,             # [q_tile_cap, 32, 128] bf16
        o_tile_ref,             # [q_tile_cap, 32, 128] bf16
        acc_dec_ref,            # [8, 32, 128] f32 (batched decode accumulator)
        m_dec_ref,              # [8, 32, 128] f32 (batched decode running max)
        l_dec_ref,              # [8, 32, 128] f32 (batched decode running sum)
        page_grp_smem,          # [2, 8 * pages_per_seq] int32 (SMEM scratch) or None
        # Semaphores
        dma_sems,               # [6] or [7] DMA semaphores
    ):
        pages_per_seq = (
            pages_per_seq_static
            if use_hbm_page_indices
            else (page_indices_ref.shape[0] // kv_lens_ref.shape[0])
        )
        num_src_chunks = new_packed_hbm_ref.shape[0] // PAGE_SIZE
        decode_end = distribution_ref[0]
        total_reqs = distribution_ref[2]
        q_tile_cap = q_tile_ref.shape[0]
        upd_page_ref = upd_page_x2_ref.at[0]
        tree_size = (
            tree_bits_ref.shape[0] // kv_lens_ref.shape[0] if has_tree_mask else 1
        )
        mask_val = jnp.float32(mask_val_py)
        sm_scale_f32 = jnp.float32(sm_scale_py)
        sm_scale_log2e_f32 = jnp.float32(sm_scale_log2e_py)
        log2e_f32 = jnp.float32(log2e_py)

        def _load_req_pages(req_idx, kv_len):
            if use_hbm_page_indices:
                if pages_per_seq > 128:
                    def _load_short():
                        cp = pltpu.make_async_copy(
                            page_indices_hbm_ref.at[
                                pl.ds(pl.multiple_of(req_idx * pages_per_seq, 128), 128)
                            ],
                            page_grp_smem.at[0, 0:128],
                            dma_sems.at[6],
                        )
                        cp.start()
                        cp.wait()

                    def _load_full():
                        cp = pltpu.make_async_copy(
                            page_indices_hbm_ref.at[
                                pl.ds(
                                    pl.multiple_of(req_idx * pages_per_seq, 128),
                                    pages_per_seq,
                                )
                            ],
                            page_grp_smem.at[0, 0:pages_per_seq],
                            dma_sems.at[6],
                        )
                        cp.start()
                        cp.wait()

                    lax.cond(kv_len <= 128 * PAGE_SIZE, _load_short, _load_full)
                else:
                    cp = pltpu.make_async_copy(
                        page_indices_hbm_ref.at[
                            pl.ds(
                                pl.multiple_of(req_idx * pages_per_seq, 128),
                                pages_per_seq,
                            )
                        ],
                        page_grp_smem.at[0, 0:pages_per_seq],
                        dma_sems.at[6],
                    )
                    cp.start()
                    cp.wait()

        def _load_grp_pages(g_idx):
            if use_hbm_page_indices:
                grp_stride = 8 * pages_per_seq
                slot = g_idx & 1
                cp = pltpu.make_async_copy(
                    page_indices_hbm_ref.at[
                        pl.ds(pl.multiple_of(g_idx * grp_stride, 128), grp_stride)
                    ],
                    page_grp_smem.at[slot],
                    dma_sems.at[6],
                )
                cp.start()
                cp.wait()

        def _get_req_phys(req_idx, p):
            if use_hbm_page_indices:
                return page_grp_smem[0, p]
            return page_indices_ref[req_idx * pages_per_seq + p]

        # Indices for VREG masks
        row_iota = lax.broadcasted_iota(jnp.int32, (PAGE_SIZE, HEAD_DIM), 0)
        row8_iota = lax.broadcasted_iota(jnp.int32, (8, HEAD_DIM), 0)
        lane_iota_meta = lax.broadcasted_iota(jnp.int32, (META_ROWS, PAGE_SIZE), 1)
        k_iota_128 = lax.broadcasted_iota(jnp.int32, (1, PAGE_SIZE), 1)
        k_iota_bkv = lax.broadcasted_iota(jnp.int32, (1, bkv_toks), 1)

        def _update_req_pages(req_idx, q_start, q_len, kv_len):
            """Write new tokens [q_start : q_start + q_len) into kv_cache pages."""
            prefix_len = kv_len - q_len
            p_start = prefix_len // PAGE_SIZE
            p_end = (kv_len - 1) // PAGE_SIZE

            def _update_one_page(p, _):
                page_tok_start = p * PAGE_SIZE
                dst_lo = jnp.maximum(prefix_len - page_tok_start, 0)
                dst_hi = jnp.minimum(kv_len - page_tok_start, PAGE_SIZE)
                n_tok = dst_hi - dst_lo
                src_lo = q_start + (page_tok_start + dst_lo - prefix_len)
                phys_page = _get_req_phys(req_idx, p)

                chunk0 = src_lo // PAGE_SIZE
                src_off = src_lo - chunk0 * PAGE_SIZE
                n_from_0 = jnp.minimum(n_tok, PAGE_SIZE - src_off)
                need_1 = n_from_0 < n_tok
                chunk1 = jnp.minimum(chunk0 + 1, num_src_chunks - 1)

                is_full_aligned = (dst_lo == 0) & (dst_hi == PAGE_SIZE) & (src_off == 0)

                def _fast_full_write():
                    d_copy = pltpu.make_async_copy(
                        new_packed_hbm_ref.at[pl.ds(chunk0 * PAGE_SIZE, PAGE_SIZE), :],
                        upd_page_ref.at[0:PAGE_SIZE, :],
                        dma_sems.at[2],
                    )
                    m_copy = pltpu.make_async_copy(
                        new_meta_hbm_ref.at[:, pl.ds(chunk0 * PAGE_SIZE, PAGE_SIZE)],
                        upd_page_ref.at[PAGE_SIZE:PAGE_ROWS, :],
                        dma_sems.at[3],
                    )
                    d_copy.start()
                    m_copy.start()
                    d_copy.wait()
                    m_copy.wait()

                def _general_rmw():
                    p_read = pltpu.make_async_copy(
                        updated_kv_hbm_ref.at[phys_page, :, :],
                        upd_page_ref,
                        dma_sems.at[2],
                    )
                    d0_read = pltpu.make_async_copy(
                        new_packed_hbm_ref.at[pl.ds(chunk0 * PAGE_SIZE, PAGE_SIZE), :],
                        src_data_ref.at[0],
                        dma_sems.at[3],
                    )
                    m0_read = pltpu.make_async_copy(
                        new_meta_hbm_ref.at[:, pl.ds(chunk0 * PAGE_SIZE, PAGE_SIZE)],
                        src_meta_ref.at[0],
                        dma_sems.at[3],
                    )
                    p_read.start()
                    d0_read.start()
                    m0_read.start()

                    def _fetch_c1():
                        d1_read = pltpu.make_async_copy(
                            new_packed_hbm_ref.at[
                                pl.ds(chunk1 * PAGE_SIZE, PAGE_SIZE), :
                            ],
                            src_data_ref.at[1],
                            dma_sems.at[0],
                        )
                        m1_read = pltpu.make_async_copy(
                            new_meta_hbm_ref.at[:, pl.ds(chunk1 * PAGE_SIZE, PAGE_SIZE)],
                            src_meta_ref.at[1],
                            dma_sems.at[0],
                        )
                        d1_read.start()
                        m1_read.start()
                        d1_read.wait()
                        m1_read.wait()

                    lax.cond(need_1, _fetch_c1, lambda: None)
                    p_read.wait()
                    d0_read.wait()
                    m0_read.wait()

                    shift0 = (dst_lo - src_off) & (PAGE_SIZE - 1)
                    old_data = upd_page_ref[0:PAGE_SIZE, :]
                    r0_data = pltpu.roll(src_data_ref[0], shift0, axis=0)
                    mask0_d = (row_iota >= dst_lo) & (row_iota < dst_lo + n_from_0)
                    merged_data = jnp.where(mask0_d, r0_data, old_data)

                    old_meta = upd_page_ref[PAGE_SIZE:PAGE_ROWS, :]
                    r0_meta = pltpu.roll(src_meta_ref[0], shift0, axis=1)
                    mask0_m = (lane_iota_meta >= dst_lo) & (
                        lane_iota_meta < dst_lo + n_from_0
                    )
                    merged_meta = jnp.where(mask0_m, r0_meta, old_meta)

                    def _merge_c1(args):
                        md, mm = args
                        dst1 = dst_lo + n_from_0
                        shift1 = dst1 & (PAGE_SIZE - 1)
                        r1_data = pltpu.roll(src_data_ref[1], shift1, axis=0)
                        mask1_d = (row_iota >= dst1) & (row_iota < dst_hi)
                        md = jnp.where(mask1_d, r1_data, md)

                        r1_meta = pltpu.roll(src_meta_ref[1], shift1, axis=1)
                        mask1_m = (lane_iota_meta >= dst1) & (lane_iota_meta < dst_hi)
                        mm = jnp.where(mask1_m, r1_meta, mm)
                        return md, mm

                    merged_data, merged_meta = lax.cond(
                        need_1, _merge_c1, lambda a: a, (merged_data, merged_meta)
                    )
                    upd_page_ref[0:PAGE_SIZE, :] = merged_data
                    upd_page_ref[PAGE_SIZE:PAGE_ROWS, :] = merged_meta

                lax.cond(is_full_aligned, _fast_full_write, _general_rmw)

                wb = pltpu.make_async_copy(
                    upd_page_ref,
                    updated_kv_hbm_ref.at[phys_page, :, :],
                    dma_sems.at[2],
                )
                wb.start()
                wb.wait()
                return None

            lax.fori_loop(p_start, p_end + 1, _update_one_page, None)

        def _flash_step_head(
            q_mat,       # [B, 128] bf16  (B = bq * 16)
            q_sum,       # [B, 1] f32
            q_k_mat,     # [BKV, 128] bf16 (uint4 values as bf16)
            q_v_mat,     # [BKV, 128] bf16
            k_scale_1d,  # [1, BKV] f32
            v_scale_1d,  # [1, BKV] f32
            k_min_1d,    # [1, BKV] f32
            v_min_1d,    # [1, BKV] f32
            valid_mask,  # [B, BKV] bool OR None (fully valid causal fast path)
            m_prev,      # [B, 1] f32
            l_prev,      # [B, 1] f32
            acc_prev,    # [B, 128] f32
        ):
            # S = ((Q @ q_k^T) * k_scale + q_sum * k_min) * sm_scale
            # When soft_cap is None, caller pre-multiplies k_scale_1d & k_min_1d
            # by sm_scale * log2(e) on [1, BKV], saving one full [B, BKV] VPU mul!
            qk_raw = lax.dot_general(
                q_mat,
                q_k_mat,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # [B, BKV]
            if soft_cap_py is not None:
                s = (qk_raw * k_scale_1d + q_sum * k_min_1d) * sm_scale_f32
                s = jnp.tanh(s / jnp.float32(soft_cap_py)) * (
                    jnp.float32(soft_cap_py) * log2e_f32
                )
            else:
                s = qk_raw * k_scale_1d + q_sum * k_min_1d
            if valid_mask is not None:
                s = jnp.where(valid_mask, s, mask_val)

            m_curr = jnp.maximum(m_prev, jnp.max(s, axis=-1, keepdims=True))
            p = jnp.exp2(s - m_curr)
            if valid_mask is not None:
                p = jnp.where(valid_mask, p, jnp.float32(0.0))
            alpha = jnp.exp2(m_prev - m_curr)
            l_new = l_prev * alpha + jnp.sum(p, axis=-1, keepdims=True)

            # O_tile = (P * v_scale) @ q_v + sum(P * v_min, axis=-1, keepdims=True)
            # When valid_mask is provided, mask products explicitly so skipped
            # out-of-range page slots in multi-page buffers are 100% NaN-proof.
            if valid_mask is not None:
                p_vs = jnp.where(valid_mask, p * v_scale_1d, jnp.float32(0.0)).astype(
                    jnp.bfloat16
                )
                p_vm = jnp.sum(
                    jnp.where(valid_mask, p * v_min_1d, jnp.float32(0.0)),
                    axis=-1,
                    keepdims=True,
                )
            else:
                p_vs = (p * v_scale_1d).astype(jnp.bfloat16)
                p_vm = jnp.sum(p * v_min_1d, axis=-1, keepdims=True)
            pv = lax.dot_general(
                p_vs,
                q_v_mat,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            acc_new = acc_prev * alpha + pv + p_vm
            return m_curr, l_new, acc_new

        def _flash_step_dequant_fused(
            q_mat,       # [B, 128] bf16
            k_bf16,      # [BKV, 128] bf16 (already dequantized & pre-scaled when soft_cap is None)
            v_bf16,      # [BKV, 128] bf16 (already dequantized)
            ones_128,    # [BKV, 128] bf16 (constant 1.0 to fuse sum(P) on 256-wide MXU)
            valid_mask,  # [B, BKV] bool OR None
            m_prev,      # [B, 1] f32
            acc_prev,    # [B, 256] f32 (cols 0..127 = PV, cols 128..255 = row-sum l)
        ):
            s = lax.dot_general(
                q_mat,
                k_bf16,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # [B, BKV]
            if soft_cap_py is not None:
                s = jnp.tanh((s * sm_scale_f32) / jnp.float32(soft_cap_py)) * (
                    jnp.float32(soft_cap_py) * log2e_f32
                )
            if valid_mask is not None:
                s = jnp.where(valid_mask, s, mask_val)

            m_curr = jnp.maximum(m_prev, jnp.max(s, axis=-1, keepdims=True))
            p = jnp.exp2(s - m_curr)
            if valid_mask is not None:
                p = jnp.where(valid_mask, p, jnp.float32(0.0))
            alpha = jnp.exp2(m_prev - m_curr)
            # Fuse PV [B, 128] and sum(P) [B, 128] into one [B, BKV] @ [BKV, 256]
            # matmul so TPU v6e's 256x256 MXU computes row-sum l in its upper 128
            # columns for free, eliminating the costly [B, BKV] VPU reduction.
            v_aug = jnp.concatenate([v_bf16, ones_128], axis=1)
            pv_aug = lax.dot_general(
                p.astype(jnp.bfloat16),
                v_aug,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            acc_new = acc_prev * alpha + pv_aug
            return m_curr, acc_new

        def _unpack_pages_dequant(sem_idx, n_pages: int):
            """Unpack and directly dequantize [BKV, 128] K/V in O(BKV*128) VPU ops."""
            if n_pages == 1:
                data_i32 = page_x2_ref[sem_idx, 0:PAGE_SIZE, :].astype(jnp.int32)
                meta_f32 = pltpu.bitcast(
                    page_x2_ref[sem_idx, PAGE_SIZE:PAGE_ROWS, :], jnp.bfloat16
                ).astype(jnp.float32)
            else:
                page_x2_4d = page_x2_ref.reshape(
                    2, page_x2_ref.shape[1] // PAGE_ROWS, PAGE_ROWS, HEAD_DIM
                )
                data_i32 = (
                    page_x2_4d[sem_idx, 0:n_pages, 0:PAGE_SIZE, :]
                    .reshape(n_pages * PAGE_SIZE, HEAD_DIM)
                    .astype(jnp.int32)
                )
                meta_3d = pltpu.bitcast(
                    page_x2_4d[sem_idx, 0:n_pages, PAGE_SIZE:PAGE_ROWS, :],
                    jnp.bfloat16,
                ).astype(jnp.float32)
                meta_f32 = jnp.transpose(meta_3d, (1, 0, 2)).reshape(
                    META_ROWS, n_pages * PAGE_SIZE
                )

            k_mul = sm_scale_log2e_f32 if soft_cap_py is None else jnp.float32(1.0)
            k0_s = (meta_f32[0, :] * k_mul)[:, None]
            v0_s = meta_f32[1, :][:, None]
            k1_s = (meta_f32[2, :] * k_mul)[:, None]
            v1_s = meta_f32[3, :][:, None]
            k0_m = (meta_f32[4, :] * k_mul)[:, None]
            v0_m = meta_f32[5, :][:, None]
            k1_m = (meta_f32[6, :] * k_mul)[:, None]
            v1_m = meta_f32[7, :][:, None]

            mask_4b = jnp.int32(0xF)
            k0 = ((data_i32 & mask_4b).astype(jnp.float32) * k0_s + k0_m).astype(
                jnp.bfloat16
            )
            v0 = (
                ((data_i32 >> jnp.int32(4)) & mask_4b).astype(jnp.float32) * v0_s
                + v0_m
            ).astype(jnp.bfloat16)
            k1 = (
                ((data_i32 >> jnp.int32(8)) & mask_4b).astype(jnp.float32) * k1_s
                + k1_m
            ).astype(jnp.bfloat16)
            v1 = (
                ((data_i32 >> jnp.int32(12)) & mask_4b).astype(jnp.float32) * v1_s
                + v1_m
            ).astype(jnp.bfloat16)
            return k0, v0, k1, v1

        def _unpack_pages(sem_idx, n_pages: int, page_offset: int = 0):
            # Use signed int32 (NOT uint32!) so int32->float32 lowers to a single
            # hardware VCVT instruction instead of 6-op unsigned emulation.
            # Masking with & 0xF clears the sign bit so values are exact [0..15].
            base_row = page_offset * PAGE_ROWS
            if n_pages == 1:
                data_i32 = page_x2_ref[
                    sem_idx, base_row : base_row + PAGE_SIZE, :
                ].astype(jnp.int32)
                meta_f32 = pltpu.bitcast(
                    page_x2_ref[
                        sem_idx, base_row + PAGE_SIZE : base_row + PAGE_ROWS, :
                    ],
                    jnp.bfloat16,
                ).astype(jnp.float32)
            else:
                data_i32 = jnp.concatenate(
                    [
                        page_x2_ref[
                            sem_idx,
                            base_row + pi * PAGE_ROWS : base_row + pi * PAGE_ROWS + PAGE_SIZE,
                            :,
                        ].astype(jnp.int32)
                        for pi in range(n_pages)
                    ],
                    axis=0,
                )
                meta_f32 = jnp.concatenate(
                    [
                        pltpu.bitcast(
                            page_x2_ref[
                                sem_idx,
                                base_row + pi * PAGE_ROWS + PAGE_SIZE : base_row + (pi + 1) * PAGE_ROWS,
                                :,
                            ],
                            jnp.bfloat16,
                        ).astype(jnp.float32)
                        for pi in range(n_pages)
                    ],
                    axis=1,
                )

            mask_4b = jnp.int32(0xF)
            qk0 = (data_i32 & mask_4b).astype(jnp.float32).astype(jnp.bfloat16)
            qv0 = (
                ((data_i32 >> jnp.int32(4)) & mask_4b)
                .astype(jnp.float32)
                .astype(jnp.bfloat16)
            )
            qk1 = (
                ((data_i32 >> jnp.int32(8)) & mask_4b)
                .astype(jnp.float32)
                .astype(jnp.bfloat16)
            )
            qv1 = (
                ((data_i32 >> jnp.int32(12)) & mask_4b)
                .astype(jnp.float32)
                .astype(jnp.bfloat16)
            )
            return qk0, qv0, qk1, qv1, meta_f32

        def _attend_tile(req_idx, q_start_tile, bq_act, q_offset_in_req, q_len, kv_len, is_decode):
            """Attend one Q tile of static height `bq_static` (1 for decode, bq_prefill otherwise)."""
            bq_static = 1 if is_decode else bq_prefill
            n_pg = bkv_pages
            step_toks = n_pg * PAGE_SIZE
            b_rows = bq_static * g
            prefix_len = kv_len - q_len
            num_pages = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE

            # Max valid page for this Q tile (causal skipping!)
            max_q_pos_tile = prefix_len + jnp.minimum(
                q_offset_in_req + bq_act - 1, q_len - 1
            )
            max_pages_tile = (
                num_pages
                if has_tree_mask
                else jnp.minimum(num_pages, (max_q_pos_tile // PAGE_SIZE) + 1)
            )
            num_blks_tile = (max_pages_tile + n_pg - 1) // n_pg

            def _start_blk(blk_i, sem_i):
                p_base = blk_i * n_pg
                for pi in range(n_pg):
                    p = jnp.minimum(p_base + pi, max_pages_tile - 1)
                    phys = _get_req_phys(req_idx, p)
                    pltpu.make_async_copy(
                        updated_kv_hbm_ref.at[phys, :, :],
                        page_x2_ref.at[sem_i, pl.ds(pi * PAGE_ROWS, PAGE_ROWS), :],
                        dma_sems.at[sem_i],
                    ).start()

            def _wait_blk(blk_i, sem_i):
                p_base = blk_i * n_pg
                for pi in range(n_pg):
                    p = jnp.minimum(p_base + pi, max_pages_tile - 1)
                    phys = _get_req_phys(req_idx, p)
                    pltpu.make_async_copy(
                        updated_kv_hbm_ref.at[phys, :, :],
                        page_x2_ref.at[sem_i, pl.ds(pi * PAGE_ROWS, PAGE_ROWS), :],
                        dma_sems.at[sem_i],
                    ).wait()

            # Load Q tile [bq_static, 32, 128] overlapped with KV block 0 prefetch!
            q_flat_hbm = q_hbm_ref.reshape(q_hbm_ref.shape[0] * num_q_heads, HEAD_DIM)
            q_flat_vmem = q_tile_ref.reshape(q_tile_cap * num_q_heads, HEAD_DIM)
            q_copy = pltpu.make_async_copy(
                q_flat_hbm.at[pl.ds(q_start_tile * num_q_heads, bq_static * num_q_heads), :],
                q_flat_vmem.at[0 : bq_static * num_q_heads, :],
                dma_sems.at[2],
            )
            q_copy.start()
            _start_blk(0, 0)
            q_copy.wait()

            # Split Q into head 0 [bq_static * 16, 128] and head 1 [bq_static * 16, 128]
            q_3d = q_tile_ref[0:bq_static, :, :]  # [bq_static, 32, 128]
            q0 = q_3d[:, 0:g, :].reshape(b_rows, HEAD_DIM)
            q1 = q_3d[:, g : 2 * g, :].reshape(b_rows, HEAD_DIM)
            use_dequant_fused = (not is_decode) and (b_rows >= HEAD_DIM * 2)
            if not use_dequant_fused:
                q0_sum = jnp.sum(q0.astype(jnp.float32), axis=-1, keepdims=True)
                q1_sum = jnp.sum(q1.astype(jnp.float32), axis=-1, keepdims=True)

            # Query position per row [b_rows, 1]
            q_row_tok = lax.broadcasted_iota(jnp.int32, (b_rows, 1), 0) // g
            q_local = q_offset_in_req + q_row_tok
            q_pos = prefix_len + q_local
            min_q_pos_tile = prefix_len + q_offset_in_req

            if has_tree_mask and not is_decode:
                bits_rows = []
                for ti in range(bq_static):
                    ql_i = jnp.minimum(q_offset_in_req + ti, tree_size - 1)
                    b_i = tree_bits_ref[req_idx * tree_size + ql_i].astype(jnp.uint32)
                    bits_rows.append(jnp.full((g, 1), b_i, dtype=jnp.uint32))
                q_tree_bits = jnp.concatenate(bits_rows, axis=0)  # [b_rows, 1]
            else:
                q_tree_bits = None

            k_iota = k_iota_bkv

            if use_dequant_fused:
                ones_128 = jnp.ones((step_toks, HEAD_DIM), dtype=jnp.bfloat16)
                m0 = jnp.full((b_rows, 1), -jnp.inf, dtype=jnp.float32)
                acc0 = jnp.zeros((b_rows, 2 * HEAD_DIM), dtype=jnp.float32)
                m1 = jnp.full((b_rows, 1), -jnp.inf, dtype=jnp.float32)
                acc1 = jnp.zeros((b_rows, 2 * HEAD_DIM), dtype=jnp.float32)

                def _run_blk_fused(blk_idx, carry, use_mask: bool):
                    m0_c, acc0_c, m1_c, acc1_c = carry
                    cur_sem = blk_idx & 1
                    nxt_sem = cur_sem ^ 1
                    has_nxt = (blk_idx + 1) < num_blks_tile

                    lax.cond(
                        has_nxt, lambda: _start_blk(blk_idx + 1, nxt_sem), lambda: None
                    )
                    _wait_blk(blk_idx, cur_sem)

                    if not use_mask:
                        vm = None
                    else:
                        k_pos = blk_idx * step_toks + k_iota  # [1, step_toks]
                        if has_tree_mask:
                            k_local = k_pos - prefix_len
                            in_prefix = k_pos < prefix_len
                            in_tree = (k_local >= 0) & (k_local < q_len)
                            k_local_safe = jnp.where(in_tree, k_local, 0).astype(
                                jnp.uint32
                            )
                            bit_on = (
                                (q_tree_bits >> k_local_safe) & jnp.uint32(1)
                            ) != 0
                            vm = in_prefix | (in_tree & bit_on)
                        else:
                            vm = (k_pos <= q_pos) & (k_pos < kv_len)

                    k0_bf, v0_bf, k1_bf, v1_bf = _unpack_pages_dequant(cur_sem, n_pg)
                    m0_c, acc0_c = _flash_step_dequant_fused(
                        q0, k0_bf, v0_bf, ones_128, vm, m0_c, acc0_c
                    )
                    m1_c, acc1_c = _flash_step_dequant_fused(
                        q1, k1_bf, v1_bf, ones_128, vm, m1_c, acc1_c
                    )
                    return m0_c, acc0_c, m1_c, acc1_c

                if has_tree_mask:
                    m0, acc0, m1, acc1 = lax.fori_loop(
                        0,
                        num_blks_tile,
                        lambda bi, c: _run_blk_fused(bi, c, True),
                        (m0, acc0, m1, acc1),
                    )
                else:
                    num_full_blks = jnp.minimum(
                        num_blks_tile,
                        jnp.minimum(min_q_pos_tile, kv_len) // step_toks,
                    )
                    carry = lax.fori_loop(
                        0,
                        num_full_blks,
                        lambda bi, c: _run_blk_fused(bi, c, False),
                        (m0, acc0, m1, acc1),
                    )
                    m0, acc0, m1, acc1 = lax.fori_loop(
                        num_full_blks,
                        num_blks_tile,
                        lambda bi, c: _run_blk_fused(bi, c, True),
                        carry,
                    )

                o0 = (
                    acc0[:, 0:HEAD_DIM]
                    / jnp.maximum(acc0[:, HEAD_DIM : HEAD_DIM + 1], 1e-12)
                ).astype(jnp.bfloat16).reshape(bq_static, g, HEAD_DIM)
                o1 = (
                    acc1[:, 0:HEAD_DIM]
                    / jnp.maximum(acc1[:, HEAD_DIM : HEAD_DIM + 1], 1e-12)
                ).astype(jnp.bfloat16).reshape(bq_static, g, HEAD_DIM)
            else:
                m0 = jnp.full((b_rows, 1), -jnp.inf, dtype=jnp.float32)
                l0 = jnp.zeros((b_rows, 1), dtype=jnp.float32)
                acc0 = jnp.zeros((b_rows, HEAD_DIM), dtype=jnp.float32)
                m1 = jnp.full((b_rows, 1), -jnp.inf, dtype=jnp.float32)
                l1 = jnp.zeros((b_rows, 1), dtype=jnp.float32)
                acc1 = jnp.zeros((b_rows, HEAD_DIM), dtype=jnp.float32)

                def _run_blk(blk_idx, carry, use_mask: bool):
                    m0_c, l0_c, acc0_c, m1_c, l1_c, acc1_c = carry
                    cur_sem = blk_idx & 1
                    nxt_sem = cur_sem ^ 1
                    has_nxt = (blk_idx + 1) < num_blks_tile

                    lax.cond(
                        has_nxt, lambda: _start_blk(blk_idx + 1, nxt_sem), lambda: None
                    )
                    _wait_blk(blk_idx, cur_sem)

                    if not use_mask:
                        vm = None
                    else:
                        k_pos = blk_idx * step_toks + k_iota  # [1, step_toks]
                        if has_tree_mask and not is_decode:
                            k_local = k_pos - prefix_len
                            in_prefix = k_pos < prefix_len
                            in_tree = (k_local >= 0) & (k_local < q_len)
                            k_local_safe = jnp.where(in_tree, k_local, 0).astype(
                                jnp.uint32
                            )
                            bit_on = (
                                (q_tree_bits >> k_local_safe) & jnp.uint32(1)
                            ) != 0
                            vm = in_prefix | (in_tree & bit_on)
                        else:
                            vm = (k_pos <= q_pos) & (k_pos < kv_len)

                    qk0, qv0, qk1, qv1, meta_f32 = _unpack_pages(cur_sem, n_pg)
                    if soft_cap_py is None:
                        k0_s = meta_f32[0:1, :] * sm_scale_log2e_f32
                        k1_s = meta_f32[2:3, :] * sm_scale_log2e_f32
                        k0_m = meta_f32[4:5, :] * sm_scale_log2e_f32
                        k1_m = meta_f32[6:7, :] * sm_scale_log2e_f32
                    else:
                        k0_s = meta_f32[0:1, :]
                        k1_s = meta_f32[2:3, :]
                        k0_m = meta_f32[4:5, :]
                        k1_m = meta_f32[6:7, :]
                    v0_s = meta_f32[1:2, :]
                    v1_s = meta_f32[3:4, :]
                    v0_m = meta_f32[5:6, :]
                    v1_m = meta_f32[7:8, :]

                    m0_c, l0_c, acc0_c = _flash_step_head(
                        q0, q0_sum, qk0, qv0, k0_s, v0_s, k0_m, v0_m,
                        vm, m0_c, l0_c, acc0_c,
                    )
                    m1_c, l1_c, acc1_c = _flash_step_head(
                        q1, q1_sum, qk1, qv1, k1_s, v1_s, k1_m, v1_m,
                        vm, m1_c, l1_c, acc1_c,
                    )
                    return m0_c, l0_c, acc0_c, m1_c, l1_c, acc1_c

                if has_tree_mask and not is_decode:
                    m0, l0, acc0, m1, l1, acc1 = lax.fori_loop(
                        0,
                        num_blks_tile,
                        lambda bi, c: _run_blk(bi, c, True),
                        (m0, l0, acc0, m1, l1, acc1),
                    )
                else:
                    num_full_blks = jnp.minimum(
                        num_blks_tile,
                        jnp.minimum(min_q_pos_tile, kv_len) // step_toks,
                    )
                    carry = lax.fori_loop(
                        0,
                        num_full_blks,
                        lambda bi, c: _run_blk(bi, c, False),
                        (m0, l0, acc0, m1, l1, acc1),
                    )
                    m0, l0, acc0, m1, l1, acc1 = lax.fori_loop(
                        num_full_blks,
                        num_blks_tile,
                        lambda bi, c: _run_blk(bi, c, True),
                        carry,
                    )

                o0 = (acc0 / jnp.maximum(l0, 1e-12)).astype(jnp.bfloat16).reshape(
                    bq_static, g, HEAD_DIM
                )
                o1 = (acc1 / jnp.maximum(l1, 1e-12)).astype(jnp.bfloat16).reshape(
                    bq_static, g, HEAD_DIM
                )
            o_tile_ref[0:bq_static, 0:g, :] = o0
            o_tile_ref[0:bq_static, g : 2 * g, :] = o1

            # Store ONLY bq_act tokens back to o_hbm_ref (bq_act * 32 is always a multiple of 8!)
            o_flat_hbm = o_hbm_ref.reshape(o_hbm_ref.shape[0] * num_q_heads, HEAD_DIM)
            o_flat_vmem = o_tile_ref.reshape(q_tile_cap * num_q_heads, HEAD_DIM)
            o_copy = pltpu.make_async_copy(
                o_flat_vmem.at[pl.ds(0, bq_act * num_q_heads), :],
                o_flat_hbm.at[pl.ds(q_start_tile * num_q_heads, bq_act * num_q_heads), :],
                dma_sems.at[2],
            )
            o_copy.start()
            o_copy.wait()

        def _req_body(req_idx, _):
            q_start = cu_q_lens_ref[req_idx]
            q_end = cu_q_lens_ref[req_idx + 1]
            q_len = q_end - q_start
            kv_len = kv_lens_ref[req_idx]

            def _run_req():
                # Fast path: single-token decode whose entire context fits in
                # page 0 (kv_len <= 128). Update page 0 in upd_page_ref, start
                # async HBM writeback, and attend directly from upd_page_ref
                # without a redundant HBM re-read!
                is_single_page_dec = (
                    (not skip_kv_update)
                    and (not has_tree_mask)
                    and True
                )

                def _do_single_page_decode():
                    phys_page = (
                        page_indices_ref[req_idx]
                        if use_hbm_page_indices
                        else page_indices_ref[req_idx * pages_per_seq + 0]
                    )
                    dst_lo = kv_len - 1
                    chunk0 = q_start // PAGE_SIZE
                    src_off = q_start - chunk0 * PAGE_SIZE

                    # Overlap Q load + existing page load + new token chunk load
                    q_flat_hbm = q_hbm_ref.reshape(
                        q_hbm_ref.shape[0] * num_q_heads, HEAD_DIM
                    )
                    q_flat_vmem = q_tile_ref.reshape(
                        q_tile_cap * num_q_heads, HEAD_DIM
                    )
                    q_copy = pltpu.make_async_copy(
                        q_flat_hbm.at[pl.ds(q_start * num_q_heads, num_q_heads), :],
                        q_flat_vmem.at[0:num_q_heads, :],
                        dma_sems.at[0],
                    )
                    p_read = pltpu.make_async_copy(
                        updated_kv_hbm_ref.at[phys_page, :, :],
                        upd_page_ref,
                        dma_sems.at[1],
                    )
                    d0_read = pltpu.make_async_copy(
                        new_packed_hbm_ref.at[pl.ds(chunk0 * PAGE_SIZE, PAGE_SIZE), :],
                        src_data_ref.at[0],
                        dma_sems.at[2],
                    )
                    m0_read = pltpu.make_async_copy(
                        new_meta_hbm_ref.at[:, pl.ds(chunk0 * PAGE_SIZE, PAGE_SIZE)],
                        src_meta_ref.at[0],
                        dma_sems.at[2],
                    )
                    q_copy.start()
                    p_read.start()
                    d0_read.start()
                    m0_read.start()
                    p_read.wait()
                    d0_read.wait()
                    m0_read.wait()

                    shift0 = (dst_lo - src_off) & (PAGE_SIZE - 1)
                    merged_data = jnp.where(
                        row_iota == dst_lo,
                        pltpu.roll(src_data_ref[0], shift0, axis=0),
                        upd_page_ref[0:PAGE_SIZE, :],
                    )
                    merged_meta = jnp.where(
                        lane_iota_meta == dst_lo,
                        pltpu.roll(src_meta_ref[0], shift0, axis=1),
                        upd_page_ref[PAGE_SIZE:PAGE_ROWS, :],
                    )
                    upd_page_ref[0:PAGE_SIZE, :] = merged_data
                    upd_page_ref[PAGE_SIZE:PAGE_ROWS, :] = merged_meta

                    # Start async HBM writeback while we attend directly from merged_data/meta!
                    wb = pltpu.make_async_copy(
                        upd_page_ref,
                        updated_kv_hbm_ref.at[phys_page, :, :],
                        dma_sems.at[3],
                    )
                    wb.start()
                    q_copy.wait()

                    q_3d = q_tile_ref[0:1, :, :]
                    q0 = q_3d[:, 0:g, :].reshape(g, HEAD_DIM)
                    q1 = q_3d[:, g : 2 * g, :].reshape(g, HEAD_DIM)
                    q0_sum = jnp.sum(q0.astype(jnp.float32), axis=-1, keepdims=True)
                    q1_sum = jnp.sum(q1.astype(jnp.float32), axis=-1, keepdims=True)

                    data_i32 = merged_data.astype(jnp.int32)
                    meta_f32 = pltpu.bitcast(merged_meta, jnp.bfloat16).astype(
                        jnp.float32
                    )
                    mask_4b = jnp.int32(0xF)
                    qk0 = (data_i32 & mask_4b).astype(jnp.float32).astype(jnp.bfloat16)
                    qv0 = (
                        ((data_i32 >> jnp.int32(4)) & mask_4b)
                        .astype(jnp.float32)
                        .astype(jnp.bfloat16)
                    )
                    qk1 = (
                        ((data_i32 >> jnp.int32(8)) & mask_4b)
                        .astype(jnp.float32)
                        .astype(jnp.bfloat16)
                    )
                    qv1 = (
                        ((data_i32 >> jnp.int32(12)) & mask_4b)
                        .astype(jnp.float32)
                        .astype(jnp.bfloat16)
                    )

                    valid_mask = jnp.broadcast_to(k_iota_128 < kv_len, (g, PAGE_SIZE))
                    m_init = jnp.full((g, 1), -jnp.inf, dtype=jnp.float32)
                    l_init = jnp.zeros((g, 1), dtype=jnp.float32)
                    acc_init = jnp.zeros((g, HEAD_DIM), dtype=jnp.float32)

                    if soft_cap_py is None:
                        k0_s = meta_f32[0:1, :] * sm_scale_log2e_f32
                        k1_s = meta_f32[2:3, :] * sm_scale_log2e_f32
                        k0_m = meta_f32[4:5, :] * sm_scale_log2e_f32
                        k1_m = meta_f32[6:7, :] * sm_scale_log2e_f32
                    else:
                        k0_s = meta_f32[0:1, :]
                        k1_s = meta_f32[2:3, :]
                        k0_m = meta_f32[4:5, :]
                        k1_m = meta_f32[6:7, :]

                    _, l0, acc0 = _flash_step_head(
                        q0, q0_sum, qk0, qv0,
                        k0_s, meta_f32[1:2, :],
                        k0_m, meta_f32[5:6, :],
                        valid_mask, m_init, l_init, acc_init,
                    )
                    _, l1, acc1 = _flash_step_head(
                        q1, q1_sum, qk1, qv1,
                        k1_s, meta_f32[3:4, :],
                        k1_m, meta_f32[7:8, :],
                        valid_mask, m_init, l_init, acc_init,
                    )
                    o_tile_ref[0:1, 0:g, :] = (
                        (acc0 / jnp.maximum(l0, 1e-12))
                        .astype(jnp.bfloat16)
                        .reshape(1, g, HEAD_DIM)
                    )
                    o_tile_ref[0:1, g : 2 * g, :] = (
                        (acc1 / jnp.maximum(l1, 1e-12))
                        .astype(jnp.bfloat16)
                        .reshape(1, g, HEAD_DIM)
                    )

                    o_flat_hbm = o_hbm_ref.reshape(
                        o_hbm_ref.shape[0] * num_q_heads, HEAD_DIM
                    )
                    o_flat_vmem = o_tile_ref.reshape(
                        q_tile_cap * num_q_heads, HEAD_DIM
                    )
                    o_copy = pltpu.make_async_copy(
                        o_flat_vmem.at[0:num_q_heads, :],
                        o_flat_hbm.at[pl.ds(q_start * num_q_heads, num_q_heads), :],
                        dma_sems.at[0],
                    )
                    o_copy.start()
                    wb.wait()
                    o_copy.wait()

                def _do_general_req():
                    _load_req_pages(req_idx, kv_len)
                    if not skip_kv_update:
                        _update_req_pages(req_idx, q_start, q_len, kv_len)

                    def _do_decode():
                        _attend_tile(
                            req_idx, q_start, 1, 0, q_len, kv_len, is_decode=True
                        )

                    def _do_prefill():
                        num_tiles = (q_len + bq_prefill - 1) // bq_prefill

                        def _tile_body(t_idx, _):
                            q_off = t_idx * bq_prefill
                            bq_act = jnp.minimum(bq_prefill, q_len - q_off)
                            _attend_tile(
                                req_idx,
                                q_start + q_off,
                                bq_act,
                                q_off,
                                q_len,
                                kv_len,
                                is_decode=False,
                            )
                            return None

                        lax.fori_loop(0, num_tiles, _tile_body, None)

                    lax.cond(q_len == 1, _do_decode, _do_prefill)

                if is_single_page_dec:
                    lax.cond(
                        (q_len == 1) & (kv_len <= PAGE_SIZE),
                        _do_single_page_decode,
                        _do_general_req,
                    )
                else:
                    _do_general_req()

            lax.cond((q_len > 0) & (kv_len > 0), _run_req, lambda: None)
            return None

        def _run_pipelined_batch_decode(n_dec):
            """8-way batched-DMA cross-group pipelined decode for [0 .. n_dec).

            Mirrors Google batched_rpa's concurrency model to hide TPU v6e's
            ~700 ns HBM random-read latency across 8 requests per semaphore:
              1. Preloads shared chunk-0 packed KV [0:128] & meta [8, 128] ONCE.
              2. Loads all n_dec queries in ONE single DMA overlapped with Phase 1.
              3. Phase 1: 8-way batched 8-row sub-tile RMW updates (16 groups for
                 c=128 instead of 128 sequential stalls -> 8x fewer HBM waits).
              4. Phase 2: 8-way batched adaptive 1P/2P/4P cross-group double-
                 buffered attention (up to 32 pages in flight simultaneously!).
              5. Writes all n_dec outputs back to HBM in ONE single DMA.
            """
            b_dec = 8
            n_grps = (n_dec + b_dec - 1) // b_dec
            q_flat_hbm = q_hbm_ref.reshape(q_hbm_ref.shape[0] * num_q_heads, HEAD_DIM)
            q_flat_vmem = q_tile_ref.reshape(q_tile_cap * num_q_heads, HEAD_DIM)
            o_flat_hbm = o_hbm_ref.reshape(o_hbm_ref.shape[0] * num_q_heads, HEAD_DIM)
            o_flat_vmem = o_tile_ref.reshape(q_tile_cap * num_q_heads, HEAD_DIM)

            # Start batched Q load immediately (overlaps with all of Phase 1!)
            q_all_copy = pltpu.make_async_copy(
                q_flat_hbm.at[pl.ds(0, n_dec * num_q_heads), :],
                q_flat_vmem.at[pl.ds(0, n_dec * num_q_heads), :],
                dma_sems.at[5],
            )
            q_all_copy.start()

            # Phase 1: 8-way batched double-buffered 8-row sub-tile RMW updates
            if not skip_kv_update:
                d0_pre = pltpu.make_async_copy(
                    new_packed_hbm_ref.at[0:PAGE_SIZE, :],
                    src_data_ref.at[0],
                    dma_sems.at[4],
                )
                m0_pre = pltpu.make_async_copy(
                    new_meta_hbm_ref.at[:, 0:PAGE_SIZE],
                    src_meta_ref.at[0],
                    dma_sems.at[4],
                )
                d0_pre.start()
                m0_pre.start()

                def _req_upd_addrs(r_idx):
                    kvl = jnp.maximum(kv_lens_ref[r_idx], 1)
                    if use_hbm_page_indices:
                        phys = page_indices_ref[r_idx]
                    else:
                        p_last = (kvl - 1) // PAGE_SIZE
                        phys = page_indices_ref[r_idx * pages_per_seq + p_last]
                    row8 = (((kvl - 1) & (PAGE_SIZE - 1)) // 8) * 8
                    return phys, row8

                def _start_upd_grp_rd(g_idx, slot):
                    r_base = g_idx * b_dec
                    for bi in range(b_dec):
                        r = r_base + bi
                        v_off = bi * 16

                        def _do_rd(r_=r, vo_=v_off):
                            phys, row8 = _req_upd_addrs(r_)
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, pl.ds(row8, 8), :],
                                upd_page_x2_ref.at[slot, vo_ : vo_ + 8, :],
                                dma_sems.at[slot],
                            ).start()
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, PAGE_SIZE:PAGE_ROWS, :],
                                upd_page_x2_ref.at[slot, vo_ + 8 : vo_ + 16, :],
                                dma_sems.at[slot],
                            ).start()

                        lax.cond(r < n_dec, _do_rd, lambda: None)

                def _wait_upd_grp_rd(g_idx, slot):
                    r_base = g_idx * b_dec
                    for bi in range(b_dec):
                        r = r_base + bi
                        v_off = bi * 16

                        def _do_wt(r_=r, vo_=v_off):
                            phys, row8 = _req_upd_addrs(r_)
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, pl.ds(row8, 8), :],
                                upd_page_x2_ref.at[slot, vo_ : vo_ + 8, :],
                                dma_sems.at[slot],
                            ).wait()
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, PAGE_SIZE:PAGE_ROWS, :],
                                upd_page_x2_ref.at[slot, vo_ + 8 : vo_ + 16, :],
                                dma_sems.at[slot],
                            ).wait()

                        lax.cond(r < n_dec, _do_wt, lambda: None)

                def _start_upd_grp_wb(g_idx, slot):
                    r_base = g_idx * b_dec
                    for bi in range(b_dec):
                        r = r_base + bi
                        v_off = bi * 16

                        def _do_wb(r_=r, vo_=v_off):
                            phys, row8 = _req_upd_addrs(r_)
                            pltpu.make_async_copy(
                                upd_page_x2_ref.at[slot, vo_ : vo_ + 8, :],
                                updated_kv_hbm_ref.at[phys, pl.ds(row8, 8), :],
                                dma_sems.at[2 + slot],
                            ).start()
                            pltpu.make_async_copy(
                                upd_page_x2_ref.at[slot, vo_ + 8 : vo_ + 16, :],
                                updated_kv_hbm_ref.at[phys, PAGE_SIZE:PAGE_ROWS, :],
                                dma_sems.at[2 + slot],
                            ).start()

                        lax.cond(r < n_dec, _do_wb, lambda: None)

                def _wait_upd_grp_wb(g_idx, slot):
                    r_base = g_idx * b_dec
                    for bi in range(b_dec):
                        r = r_base + bi
                        v_off = bi * 16

                        def _do_ww(r_=r, vo_=v_off):
                            phys, row8 = _req_upd_addrs(r_)
                            pltpu.make_async_copy(
                                upd_page_x2_ref.at[slot, vo_ : vo_ + 8, :],
                                updated_kv_hbm_ref.at[phys, pl.ds(row8, 8), :],
                                dma_sems.at[2 + slot],
                            ).wait()
                            pltpu.make_async_copy(
                                upd_page_x2_ref.at[slot, vo_ + 8 : vo_ + 16, :],
                                updated_kv_hbm_ref.at[phys, PAGE_SIZE:PAGE_ROWS, :],
                                dma_sems.at[2 + slot],
                            ).wait()

                        lax.cond(r < n_dec, _do_ww, lambda: None)

                _start_upd_grp_rd(0, 0)
                d0_pre.wait()
                m0_pre.wait()
                src_m0 = src_meta_ref[0]

                def _upd_grp_body(g_idx, _):
                    cur = g_idx & 1
                    nxt = cur ^ 1

                    def _pf_next():
                        lax.cond(
                            g_idx >= 1,
                            lambda: _wait_upd_grp_wb(g_idx - 1, nxt),
                            lambda: None,
                        )
                        _start_upd_grp_rd(g_idx + 1, nxt)

                    lax.cond(g_idx + 1 < n_grps, _pf_next, lambda: None)
                    _wait_upd_grp_rd(g_idx, cur)

                    r_base = g_idx * b_dec
                    for bi in range(b_dec):
                        r = r_base + bi
                        v_off = bi * 16

                        def _merge_one(r_=r, vo_=v_off):
                            kvl = kv_lens_ref[r_]
                            q_st = cu_q_lens_ref[r_]
                            dst_lo = (kvl - 1) & (PAGE_SIZE - 1)
                            dst_sub = dst_lo & 7
                            src_row8_base = (q_st // 8) * 8
                            src_sub = q_st & 7
                            shift_d8 = (dst_sub - src_sub) & 7
                            shift_m = (dst_lo - q_st) & (PAGE_SIZE - 1)

                            src_d8 = src_data_ref[0, pl.ds(src_row8_base, 8), :]
                            old_d8 = upd_page_x2_ref[cur, vo_ : vo_ + 8, :]
                            old_m = upd_page_x2_ref[cur, vo_ + 8 : vo_ + 16, :]
                            upd_page_x2_ref[cur, vo_ : vo_ + 8, :] = jnp.where(
                                row8_iota == dst_sub,
                                pltpu.roll(src_d8, shift_d8, axis=0),
                                old_d8,
                            )
                            upd_page_x2_ref[cur, vo_ + 8 : vo_ + 16, :] = jnp.where(
                                lane_iota_meta == dst_lo,
                                pltpu.roll(src_m0, shift_m, axis=1),
                                old_m,
                            )

                        lax.cond(r < n_dec, _merge_one, lambda: None)

                    _start_upd_grp_wb(g_idx, cur)
                    return None

                lax.fori_loop(0, n_grps, _upd_grp_body, None)
                last_g = n_grps - 1
                _wait_upd_grp_wb(last_g, last_g & 1)
                lax.cond(
                    n_grps >= 2,
                    lambda: _wait_upd_grp_wb(n_grps - 2, (n_grps - 2) & 1),
                    lambda: None,
                )

            # Phase 2: 8-way batched cross-group double-buffered decode
            n_pg_dec = min(bkv_pages, 4)
            step_toks_d = n_pg_dec * PAGE_SIZE
            k_iota_d = lax.broadcasted_iota(jnp.int32, (1, step_toks_d), 1)

            def _run_phase2_batched():

                def _start_grp_blk(g_idx, blk_i, sem_i):
                    r_base = g_idx * b_dec
                    p_base = blk_i * n_pg_dec
                    g_slot = g_idx & 1
                    for bi in range(b_dec):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_dec - 1)
                        n_pages_r = (
                            jnp.maximum(kv_lens_ref[r_safe], 1) + PAGE_SIZE - 1
                        ) // PAGE_SIZE
                        for pi in range(n_pg_dec):
                            p = p_base + pi
                            valid_p = (r < n_dec) & (p < n_pages_r)
                            dst_row = (bi * n_pg_dec + pi) * PAGE_ROWS

                            def _do_cp(r_=r_safe, bi_=bi, p_=p, dr_=dst_row):
                                phys = (
                                    page_grp_smem[g_slot, bi_ * pages_per_seq + p_]
                                    if use_hbm_page_indices
                                    else page_indices_ref[r_ * pages_per_seq + p_]
                                )
                                pltpu.make_async_copy(
                                    updated_kv_hbm_ref.at[phys, :, :],
                                    page_x2_ref.at[sem_i, dr_ : dr_ + PAGE_ROWS, :],
                                    dma_sems.at[sem_i],
                                ).start()

                            lax.cond(valid_p, _do_cp, lambda: None)

                def _wait_grp_blk(g_idx, blk_i, sem_i):
                    r_base = g_idx * b_dec
                    p_base = blk_i * n_pg_dec
                    g_slot = g_idx & 1
                    for bi in range(b_dec):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_dec - 1)
                        n_pages_r = (
                            jnp.maximum(kv_lens_ref[r_safe], 1) + PAGE_SIZE - 1
                        ) // PAGE_SIZE
                        for pi in range(n_pg_dec):
                            p = p_base + pi
                            valid_p = (r < n_dec) & (p < n_pages_r)
                            dst_row = (bi * n_pg_dec + pi) * PAGE_ROWS

                            def _do_wt(r_=r_safe, bi_=bi, p_=p, dr_=dst_row):
                                phys = (
                                    page_grp_smem[g_slot, bi_ * pages_per_seq + p_]
                                    if use_hbm_page_indices
                                    else page_indices_ref[r_ * pages_per_seq + p_]
                                )
                                pltpu.make_async_copy(
                                    updated_kv_hbm_ref.at[phys, :, :],
                                    page_x2_ref.at[sem_i, dr_ : dr_ + PAGE_ROWS, :],
                                    dma_sems.at[sem_i],
                                ).wait()

                            lax.cond(valid_p, _do_wt, lambda: None)

                _load_grp_pages(0)
                _start_grp_blk(0, 0, 0)
                q_all_copy.wait()

                def _grp_body(g_idx, cur_sem):
                    r_base = g_idx * b_dec
                    max_kvl_g = jnp.int32(1)
                    for bi in range(b_dec):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_dec - 1)
                        kvl_i = jnp.where(r < n_dec, kv_lens_ref[r_safe], jnp.int32(0))
                        max_kvl_g = jnp.maximum(max_kvl_g, kvl_i)
                    max_pages_g = (max_kvl_g + PAGE_SIZE - 1) // PAGE_SIZE
                    n_blks_g = (max_pages_g + n_pg_dec - 1) // n_pg_dec

                    # Initialize per-request accumulators in VMEM for multi-block groups
                    def _init_acc():
                        for bi in range(b_dec):
                            m_dec_ref[bi, :, :] = jnp.full(
                                (num_q_heads, HEAD_DIM), -jnp.inf, dtype=jnp.float32
                            )
                            l_dec_ref[bi, :, :] = jnp.zeros(
                                (num_q_heads, HEAD_DIM), dtype=jnp.float32
                            )
                            acc_dec_ref[bi, :, :] = jnp.zeros(
                                (num_q_heads, HEAD_DIM), dtype=jnp.float32
                            )

                    def _single_blk_grp():
                        # Fast path: entire group fits in 1 block (kv <= 128/256/512)!
                        # Zero VMEM acc round-trips; directly writes o_tile_ref!
                        nxt_sem = cur_sem ^ 1

                        def _pf_next_single():
                            _load_grp_pages(g_idx + 1)
                            _start_grp_blk(g_idx + 1, 0, nxt_sem)

                        lax.cond(
                            g_idx + 1 < n_grps,
                            _pf_next_single,
                            lambda: None,
                        )
                        _wait_grp_blk(g_idx, 0, cur_sem)

                        m_init = jnp.full((g, 1), -jnp.inf, dtype=jnp.float32)
                        l_init = jnp.zeros((g, 1), dtype=jnp.float32)
                        acc_init = jnp.zeros((g, HEAD_DIM), dtype=jnp.float32)

                        for bi in range(b_dec):
                            r = r_base + bi
                            r_safe = jnp.minimum(r, n_dec - 1)
                            kvl = jnp.where(r < n_dec, kv_lens_ref[r_safe], jnp.int32(0))
                            q_r = q_tile_ref[r_safe, :, :]
                            q0 = q_r[0:g, :]
                            q1 = q_r[g : 2 * g, :]
                            q0_sum = jnp.sum(q0.astype(jnp.float32), axis=-1, keepdims=True)
                            q1_sum = jnp.sum(q1.astype(jnp.float32), axis=-1, keepdims=True)
                            qk0, qv0, qk1, qv1, meta_f32 = _unpack_pages(
                                cur_sem, n_pg_dec, page_offset=bi * n_pg_dec
                            )
                            if soft_cap_py is None:
                                k0_s = meta_f32[0:1, :] * sm_scale_log2e_f32
                                k1_s = meta_f32[2:3, :] * sm_scale_log2e_f32
                                k0_m = meta_f32[4:5, :] * sm_scale_log2e_f32
                                k1_m = meta_f32[6:7, :] * sm_scale_log2e_f32
                            else:
                                k0_s = meta_f32[0:1, :]
                                k1_s = meta_f32[2:3, :]
                                k0_m = meta_f32[4:5, :]
                                k1_m = meta_f32[6:7, :]
                            vm = jnp.broadcast_to(k_iota_d < kvl, (g, step_toks_d))
                            _, l0, acc0 = _flash_step_head(
                                q0, q0_sum, qk0, qv0, k0_s, meta_f32[1:2, :],
                                k0_m, meta_f32[5:6, :], vm, m_init, l_init, acc_init,
                            )
                            _, l1, acc1 = _flash_step_head(
                                q1, q1_sum, qk1, qv1, k1_s, meta_f32[3:4, :],
                                k1_m, meta_f32[7:8, :], vm, m_init, l_init, acc_init,
                            )

                            def _st_o(r_=r_safe, a0_=acc0, l0_=l0, a1_=acc1, l1_=l1):
                                o_tile_ref[r_, 0:g, :] = (
                                    a0_ / jnp.maximum(l0_, 1e-12)
                                ).astype(jnp.bfloat16)
                                o_tile_ref[r_, g : 2 * g, :] = (
                                    a1_ / jnp.maximum(l1_, 1e-12)
                                ).astype(jnp.bfloat16)

                            lax.cond(r < n_dec, _st_o, lambda: None)
                        return nxt_sem

                    def _multi_blk_grp():
                        _init_acc()

                        def _blk_body(blk_i, sem_c):
                            nxt_sem = sem_c ^ 1
                            has_nxt_blk = (blk_i + 1) < n_blks_g
                            has_nxt_grp = (g_idx + 1) < n_grps

                            def _pf_next_grp():
                                def _do_pf_nxt():
                                    _load_grp_pages(g_idx + 1)
                                    _start_grp_blk(g_idx + 1, 0, nxt_sem)

                                lax.cond(
                                    has_nxt_grp,
                                    _do_pf_nxt,
                                    lambda: None,
                                )

                            lax.cond(
                                has_nxt_blk,
                                lambda: _start_grp_blk(g_idx, blk_i + 1, nxt_sem),
                                _pf_next_grp,
                            )
                            _wait_grp_blk(g_idx, blk_i, sem_c)

                            k_pos = blk_i * step_toks_d + k_iota_d
                            for bi in range(b_dec):
                                r = r_base + bi
                                r_safe = jnp.minimum(r, n_dec - 1)
                                kvl = jnp.where(
                                    r < n_dec, kv_lens_ref[r_safe], jnp.int32(0)
                                )
                                q_r = q_tile_ref[r_safe, :, :]
                                q0 = q_r[0:g, :]
                                q1 = q_r[g : 2 * g, :]
                                q0_sum = jnp.sum(
                                    q0.astype(jnp.float32), axis=-1, keepdims=True
                                )
                                q1_sum = jnp.sum(
                                    q1.astype(jnp.float32), axis=-1, keepdims=True
                                )
                                qk0, qv0, qk1, qv1, meta_f32 = _unpack_pages(
                                    sem_c, n_pg_dec, page_offset=bi * n_pg_dec
                                )
                                if soft_cap_py is None:
                                    k0_s = meta_f32[0:1, :] * sm_scale_log2e_f32
                                    k1_s = meta_f32[2:3, :] * sm_scale_log2e_f32
                                    k0_m = meta_f32[4:5, :] * sm_scale_log2e_f32
                                    k1_m = meta_f32[6:7, :] * sm_scale_log2e_f32
                                else:
                                    k0_s = meta_f32[0:1, :]
                                    k1_s = meta_f32[2:3, :]
                                    k0_m = meta_f32[4:5, :]
                                    k1_m = meta_f32[6:7, :]
                                vm = jnp.broadcast_to(k_pos < kvl, (g, step_toks_d))

                                m0_c = m_dec_ref[bi, 0:g, 0:1]
                                l0_c = l_dec_ref[bi, 0:g, 0:1]
                                acc0_c = acc_dec_ref[bi, 0:g, :]
                                m1_c = m_dec_ref[bi, g : 2 * g, 0:1]
                                l1_c = l_dec_ref[bi, g : 2 * g, 0:1]
                                acc1_c = acc_dec_ref[bi, g : 2 * g, :]

                                m0_n, l0_n, acc0_n = _flash_step_head(
                                    q0, q0_sum, qk0, qv0, k0_s, meta_f32[1:2, :],
                                    k0_m, meta_f32[5:6, :], vm, m0_c, l0_c, acc0_c,
                                )
                                m1_n, l1_n, acc1_n = _flash_step_head(
                                    q1, q1_sum, qk1, qv1, k1_s, meta_f32[3:4, :],
                                    k1_m, meta_f32[7:8, :], vm, m1_c, l1_c, acc1_c,
                                )
                                m_dec_ref[bi, 0:g, :] = jnp.broadcast_to(
                                    m0_n, (g, HEAD_DIM)
                                )
                                l_dec_ref[bi, 0:g, :] = jnp.broadcast_to(
                                    l0_n, (g, HEAD_DIM)
                                )
                                acc_dec_ref[bi, 0:g, :] = acc0_n
                                m_dec_ref[bi, g : 2 * g, :] = jnp.broadcast_to(
                                    m1_n, (g, HEAD_DIM)
                                )
                                l_dec_ref[bi, g : 2 * g, :] = jnp.broadcast_to(
                                    l1_n, (g, HEAD_DIM)
                                )
                                acc_dec_ref[bi, g : 2 * g, :] = acc1_n
                            return nxt_sem

                        end_sem = lax.fori_loop(0, n_blks_g, _blk_body, cur_sem)
                        for bi in range(b_dec):
                            r = r_base + bi
                            r_safe = jnp.minimum(r, n_dec - 1)

                            def _st_fin(r_=r_safe, bi_=bi):
                                o_tile_ref[r_, 0:g, :] = (
                                    acc_dec_ref[bi_, 0:g, :]
                                    / jnp.maximum(l_dec_ref[bi_, 0:g, 0:1], 1e-12)
                                ).astype(jnp.bfloat16)
                                o_tile_ref[r_, g : 2 * g, :] = (
                                    acc_dec_ref[bi_, g : 2 * g, :]
                                    / jnp.maximum(l_dec_ref[bi_, g : 2 * g, 0:1], 1e-12)
                                ).astype(jnp.bfloat16)

                            lax.cond(r < n_dec, _st_fin, lambda: None)
                        return end_sem

                    return lax.cond(n_blks_g == 1, _single_blk_grp, _multi_blk_grp)

                lax.fori_loop(0, n_grps, _grp_body, jnp.int32(0))

            _run_phase2_batched()

            # Write all n_dec outputs back to HBM in ONE single DMA!
            o_all_copy = pltpu.make_async_copy(
                o_flat_vmem.at[pl.ds(0, n_dec * num_q_heads), :],
                o_flat_hbm.at[pl.ds(0, n_dec * num_q_heads), :],
                dma_sems.at[4],
            )
            o_all_copy.start()
            o_all_copy.wait()

        # Use cross-request pipelined batch decode for multi-request decode
        # batches (2 <= decode_end <= min(q_tile_cap, 128)), keeping c=1 on
        # _do_single_page_decode / _req_body and prefill/tree on _req_body.
        use_batch_dec = (
            (not has_tree_mask)
            & (decode_end >= 2)
            & (decode_end <= jnp.minimum(q_tile_cap, PAGE_SIZE))
        )

        def _run_pipelined_batch_verify(n_ver, total_toks):
            """8-way batched-DMA pipelined verify for multi-request q_len <= bq_verify.

            Eliminates serial per-request HBM RTT stalls across c=16/32/64
            speculative verification (cuts 13L Global verify at c=64 from
            ~5.0 ms down to ~1.5 ms, 100% bit-exact vs _do_general_req).
            """
            b_ver = 8
            n_grps = (n_ver + b_ver - 1) // b_ver
            n_pg_v = min(bkv_pages, 4)
            step_toks_v = n_pg_v * PAGE_SIZE
            k_iota_v = lax.broadcasted_iota(jnp.int32, (1, step_toks_v), 1)
            q_iota_v = lax.broadcasted_iota(jnp.int32, (bq_verify, 1), 0)
            q_iota_vg = jnp.repeat(q_iota_v, g, axis=0)  # [bq_verify * g, 1]

            q_flat_hbm = q_hbm_ref.reshape(q_hbm_ref.shape[0] * num_q_heads, HEAD_DIM)
            q_flat_vmem = q_tile_ref.reshape(q_tile_cap * num_q_heads, HEAD_DIM)
            o_flat_hbm = o_hbm_ref.reshape(o_hbm_ref.shape[0] * num_q_heads, HEAD_DIM)
            o_flat_vmem = o_tile_ref.reshape(q_tile_cap * num_q_heads, HEAD_DIM)

            # Overlap loading ALL query tokens with Phase 1 KV cache updates!
            q_all_copy = pltpu.make_async_copy(
                q_flat_hbm.at[pl.ds(0, total_toks * num_q_heads), :],
                q_flat_vmem.at[pl.ds(0, total_toks * num_q_heads), :],
                dma_sems.at[5],
            )
            q_all_copy.start()

            # Preload ALL new_packed / new_meta chunks (up to 2 chunks = 256 tokens)
            if not skip_kv_update:
                d0_pre = pltpu.make_async_copy(
                    new_packed_hbm_ref.at[0:PAGE_SIZE, :],
                    src_data_ref.at[0],
                    dma_sems.at[4],
                )
                m0_pre = pltpu.make_async_copy(
                    new_meta_hbm_ref.at[:, 0:PAGE_SIZE],
                    src_meta_ref.at[0],
                    dma_sems.at[4],
                )
                d0_pre.start()
                m0_pre.start()
                if num_src_chunks >= 2:
                    d1_pre = pltpu.make_async_copy(
                        new_packed_hbm_ref.at[PAGE_SIZE : 2 * PAGE_SIZE, :],
                        src_data_ref.at[1],
                        dma_sems.at[4],
                    )
                    m1_pre = pltpu.make_async_copy(
                        new_meta_hbm_ref.at[:, PAGE_SIZE : 2 * PAGE_SIZE],
                        src_meta_ref.at[1],
                        dma_sems.at[4],
                    )
                    d1_pre.start()
                    m1_pre.start()

                def _req_p_bounds(r_idx):
                    q_st = cu_q_lens_ref[r_idx]
                    q_ln = cu_q_lens_ref[r_idx + 1] - q_st
                    kvl = jnp.maximum(kv_lens_ref[r_idx], 1)
                    pref = jnp.maximum(kvl - q_ln, 0)
                    p0 = pref // PAGE_SIZE
                    p1 = (kvl - 1) // PAGE_SIZE
                    return q_st, q_ln, kvl, pref, p0, p1

                def _get_grp_phys(g_slot, r_safe, bi, p):
                    if use_hbm_page_indices:
                        return page_grp_smem[g_slot, bi * pages_per_seq + p]
                    return page_indices_ref[r_safe * pages_per_seq + p]

                def _start_ver_upd_rd(g_idx, slot):
                    r_base = g_idx * b_ver
                    g_slot = g_idx & 1
                    for bi in range(b_ver):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_ver - 1)
                        _, _, _, _, p0, p1 = _req_p_bounds(r_safe)
                        dr0 = (2 * bi) * PAGE_ROWS
                        dr1 = (2 * bi + 1) * PAGE_ROWS

                        def _rd0(r_=r_safe, bi_=bi, p_=p0, dr_=dr0):
                            phys = _get_grp_phys(g_slot, r_, bi_, p_)
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, :, :],
                                page_x2_ref.at[slot, dr_ : dr_ + PAGE_ROWS, :],
                                dma_sems.at[slot],
                            ).start()

                        def _rd1(r_=r_safe, bi_=bi, p_=p1, dr_=dr1):
                            phys = _get_grp_phys(g_slot, r_, bi_, p_)
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, :, :],
                                page_x2_ref.at[slot, dr_ : dr_ + PAGE_ROWS, :],
                                dma_sems.at[slot],
                            ).start()

                        lax.cond(r < n_ver, _rd0, lambda: None)
                        lax.cond((r < n_ver) & (p1 > p0), _rd1, lambda: None)

                def _wait_ver_upd_rd(g_idx, slot):
                    r_base = g_idx * b_ver
                    g_slot = g_idx & 1
                    for bi in range(b_ver):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_ver - 1)
                        _, _, _, _, p0, p1 = _req_p_bounds(r_safe)
                        dr0 = (2 * bi) * PAGE_ROWS
                        dr1 = (2 * bi + 1) * PAGE_ROWS

                        def _wt0(r_=r_safe, bi_=bi, p_=p0, dr_=dr0):
                            phys = _get_grp_phys(g_slot, r_, bi_, p_)
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, :, :],
                                page_x2_ref.at[slot, dr_ : dr_ + PAGE_ROWS, :],
                                dma_sems.at[slot],
                            ).wait()

                        def _wt1(r_=r_safe, bi_=bi, p_=p1, dr_=dr1):
                            phys = _get_grp_phys(g_slot, r_, bi_, p_)
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, :, :],
                                page_x2_ref.at[slot, dr_ : dr_ + PAGE_ROWS, :],
                                dma_sems.at[slot],
                            ).wait()

                        lax.cond(r < n_ver, _wt0, lambda: None)
                        lax.cond((r < n_ver) & (p1 > p0), _wt1, lambda: None)

                def _start_ver_upd_wb(g_idx, slot):
                    r_base = g_idx * b_ver
                    g_slot = g_idx & 1
                    for bi in range(b_ver):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_ver - 1)
                        _, _, _, _, p0, p1 = _req_p_bounds(r_safe)
                        dr0 = (2 * bi) * PAGE_ROWS
                        dr1 = (2 * bi + 1) * PAGE_ROWS

                        def _wb0(r_=r_safe, bi_=bi, p_=p0, dr_=dr0):
                            phys = _get_grp_phys(g_slot, r_, bi_, p_)
                            pltpu.make_async_copy(
                                page_x2_ref.at[slot, dr_ : dr_ + PAGE_ROWS, :],
                                updated_kv_hbm_ref.at[phys, :, :],
                                dma_sems.at[2 + slot],
                            ).start()

                        def _wb1(r_=r_safe, bi_=bi, p_=p1, dr_=dr1):
                            phys = _get_grp_phys(g_slot, r_, bi_, p_)
                            pltpu.make_async_copy(
                                page_x2_ref.at[slot, dr_ : dr_ + PAGE_ROWS, :],
                                updated_kv_hbm_ref.at[phys, :, :],
                                dma_sems.at[2 + slot],
                            ).start()

                        lax.cond(r < n_ver, _wb0, lambda: None)
                        lax.cond((r < n_ver) & (p1 > p0), _wb1, lambda: None)

                def _wait_ver_upd_wb(g_idx, slot):
                    r_base = g_idx * b_ver
                    g_slot = g_idx & 1
                    for bi in range(b_ver):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_ver - 1)
                        _, _, _, _, p0, p1 = _req_p_bounds(r_safe)
                        dr0 = (2 * bi) * PAGE_ROWS
                        dr1 = (2 * bi + 1) * PAGE_ROWS

                        def _ww0(r_=r_safe, bi_=bi, p_=p0, dr_=dr0):
                            phys = _get_grp_phys(g_slot, r_, bi_, p_)
                            pltpu.make_async_copy(
                                page_x2_ref.at[slot, dr_ : dr_ + PAGE_ROWS, :],
                                updated_kv_hbm_ref.at[phys, :, :],
                                dma_sems.at[2 + slot],
                            ).wait()

                        def _ww1(r_=r_safe, bi_=bi, p_=p1, dr_=dr1):
                            phys = _get_grp_phys(g_slot, r_, bi_, p_)
                            pltpu.make_async_copy(
                                page_x2_ref.at[slot, dr_ : dr_ + PAGE_ROWS, :],
                                updated_kv_hbm_ref.at[phys, :, :],
                                dma_sems.at[2 + slot],
                            ).wait()

                        lax.cond(r < n_ver, _ww0, lambda: None)
                        lax.cond((r < n_ver) & (p1 > p0), _ww1, lambda: None)

                def _merge_page_in_vmem(slot, dr, p, q_st, pref, kvl, s0_d, s0_m, s1_d, s1_m):
                    pt_start = p * PAGE_SIZE
                    dst_lo = jnp.maximum(pref - pt_start, 0)
                    dst_hi = jnp.minimum(kvl - pt_start, PAGE_SIZE)
                    n_tok = dst_hi - dst_lo
                    src_lo = q_st + (pt_start + dst_lo - pref)
                    c0 = src_lo // PAGE_SIZE
                    src_off = src_lo - c0 * PAGE_SIZE
                    n_from_0 = jnp.minimum(n_tok, PAGE_SIZE - src_off)
                    shift0 = (dst_lo - src_off) & (PAGE_SIZE - 1)

                    if num_src_chunks >= 2:
                        sd0 = jnp.where(c0 == 0, s0_d, s1_d)
                        sm0 = jnp.where(c0 == 0, s0_m, s1_m)
                    else:
                        sd0 = s0_d
                        sm0 = s0_m

                    old_d = page_x2_ref[slot, dr : dr + PAGE_SIZE, :]
                    old_m = page_x2_ref[slot, dr + PAGE_SIZE : dr + PAGE_ROWS, :]
                    mask0_d = (row_iota >= dst_lo) & (row_iota < dst_lo + n_from_0)
                    mask0_m = (lane_iota_meta >= dst_lo) & (
                        lane_iota_meta < dst_lo + n_from_0
                    )
                    md = jnp.where(mask0_d, pltpu.roll(sd0, shift0, axis=0), old_d)
                    mm = jnp.where(mask0_m, pltpu.roll(sm0, shift0, axis=1), old_m)

                    if num_src_chunks >= 2:
                        dst_lo1 = dst_lo + n_from_0
                        mask1_d = (row_iota >= dst_lo1) & (row_iota < dst_hi)
                        mask1_m = (lane_iota_meta >= dst_lo1) & (
                            lane_iota_meta < dst_hi
                        )
                        md = jnp.where(mask1_d, pltpu.roll(s1_d, dst_lo1, axis=0), md)
                        mm = jnp.where(mask1_m, pltpu.roll(s1_m, dst_lo1, axis=1), mm)

                    page_x2_ref[slot, dr : dr + PAGE_SIZE, :] = md
                    page_x2_ref[slot, dr + PAGE_SIZE : dr + PAGE_ROWS, :] = mm

                _load_grp_pages(0)
                _start_ver_upd_rd(0, 0)
                d0_pre.wait()
                m0_pre.wait()
                if num_src_chunks >= 2:
                    d1_pre.wait()
                    m1_pre.wait()
                s0_d = src_data_ref[0]
                s0_m = src_meta_ref[0]
                s1_d = src_data_ref[1] if num_src_chunks >= 2 else s0_d
                s1_m = src_meta_ref[1] if num_src_chunks >= 2 else s0_m

                def _ver_upd_grp_body(g_idx, _):
                    cur = g_idx & 1
                    nxt = cur ^ 1

                    def _pf_nxt():
                        lax.cond(
                            g_idx >= 1,
                            lambda: _wait_ver_upd_wb(g_idx - 1, nxt),
                            lambda: None,
                        )
                        _load_grp_pages(g_idx + 1)
                        _start_ver_upd_rd(g_idx + 1, nxt)

                    lax.cond(g_idx + 1 < n_grps, _pf_nxt, lambda: None)
                    _wait_ver_upd_rd(g_idx, cur)

                    r_base = g_idx * b_ver
                    for bi in range(b_ver):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_ver - 1)
                        q_st, _, kvl, pref, p0, p1 = _req_p_bounds(r_safe)
                        dr0 = (2 * bi) * PAGE_ROWS
                        dr1 = (2 * bi + 1) * PAGE_ROWS

                        lax.cond(
                            r < n_ver,
                            lambda dr_=dr0, p_=p0, qs_=q_st, pr_=pref, kv_=kvl: _merge_page_in_vmem(
                                cur, dr_, p_, qs_, pr_, kv_, s0_d, s0_m, s1_d, s1_m
                            ),
                            lambda: None,
                        )
                        lax.cond(
                            (r < n_ver) & (p1 > p0),
                            lambda dr_=dr1, p_=p1, qs_=q_st, pr_=pref, kv_=kvl: _merge_page_in_vmem(
                                cur, dr_, p_, qs_, pr_, kv_, s0_d, s0_m, s1_d, s1_m
                            ),
                            lambda: None,
                        )

                    _start_ver_upd_wb(g_idx, cur)
                    return None

                lax.fori_loop(0, n_grps, _ver_upd_grp_body, None)
                last_g = n_grps - 1
                _wait_ver_upd_wb(last_g, last_g & 1)
                lax.cond(
                    n_grps >= 2,
                    lambda: _wait_ver_upd_wb(n_grps - 2, (n_grps - 2) & 1),
                    lambda: None,
                )

            # Phase 2: 8-way batched cross-group double-buffered multi-query verify
            def _start_ver_blk(g_idx, blk_i, sem_i):
                r_base = g_idx * b_ver
                p_base = blk_i * n_pg_v
                g_slot = g_idx & 1
                for bi in range(b_ver):
                    r = r_base + bi
                    r_safe = jnp.minimum(r, n_ver - 1)
                    n_pages_r = (
                        jnp.maximum(kv_lens_ref[r_safe], 1) + PAGE_SIZE - 1
                    ) // PAGE_SIZE
                    for pi in range(n_pg_v):
                        p = p_base + pi
                        valid_p = (r < n_ver) & (p < n_pages_r)
                        dst_row = (bi * n_pg_v + pi) * PAGE_ROWS

                        def _do_cp(r_=r_safe, bi_=bi, p_=p, dr_=dst_row):
                            phys = (
                                page_grp_smem[g_slot, bi_ * pages_per_seq + p_]
                                if use_hbm_page_indices
                                else page_indices_ref[r_ * pages_per_seq + p_]
                            )
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, :, :],
                                page_x2_ref.at[sem_i, dr_ : dr_ + PAGE_ROWS, :],
                                dma_sems.at[sem_i],
                            ).start()

                        lax.cond(valid_p, _do_cp, lambda: None)

            def _wait_ver_blk(g_idx, blk_i, sem_i):
                r_base = g_idx * b_ver
                p_base = blk_i * n_pg_v
                g_slot = g_idx & 1
                for bi in range(b_ver):
                    r = r_base + bi
                    r_safe = jnp.minimum(r, n_ver - 1)
                    n_pages_r = (
                        jnp.maximum(kv_lens_ref[r_safe], 1) + PAGE_SIZE - 1
                    ) // PAGE_SIZE
                    for pi in range(n_pg_v):
                        p = p_base + pi
                        valid_p = (r < n_ver) & (p < n_pages_r)
                        dst_row = (bi * n_pg_v + pi) * PAGE_ROWS

                        def _do_wt(r_=r_safe, bi_=bi, p_=p, dr_=dst_row):
                            phys = (
                                page_grp_smem[g_slot, bi_ * pages_per_seq + p_]
                                if use_hbm_page_indices
                                else page_indices_ref[r_ * pages_per_seq + p_]
                            )
                            pltpu.make_async_copy(
                                updated_kv_hbm_ref.at[phys, :, :],
                                page_x2_ref.at[sem_i, dr_ : dr_ + PAGE_ROWS, :],
                                dma_sems.at[sem_i],
                            ).wait()

                        lax.cond(valid_p, _do_wt, lambda: None)

            _load_grp_pages(0)
            _start_ver_blk(0, 0, 0)
            q_all_copy.wait()

            def _ver_grp_body(g_idx, cur_sem):
                r_base = g_idx * b_ver
                max_kvl_g = jnp.int32(1)
                for bi in range(b_ver):
                    r = r_base + bi
                    r_safe = jnp.minimum(r, n_ver - 1)
                    kvl_i = jnp.where(r < n_ver, kv_lens_ref[r_safe], jnp.int32(0))
                    max_kvl_g = jnp.maximum(max_kvl_g, kvl_i)
                max_pages_g = (max_kvl_g + PAGE_SIZE - 1) // PAGE_SIZE
                n_blks_g = (max_pages_g + n_pg_v - 1) // n_pg_v

                def _store_ver_out(q_st, q_ln, o0_bf16, o1_bf16):
                    o_new = jnp.concatenate(
                        [
                            o0_bf16.reshape(bq_verify, g, HEAD_DIM),
                            o1_bf16.reshape(bq_verify, g, HEAD_DIM),
                        ],
                        axis=1,
                    )
                    o_old = o_tile_ref[pl.ds(q_st, bq_verify), :, :]
                    q_valid = (q_iota_v < q_ln)[:, :, None]
                    o_tile_ref[pl.ds(q_st, bq_verify), :, :] = jnp.where(
                        q_valid, o_new, o_old
                    )

                def _single_blk_ver():
                    nxt_sem = cur_sem ^ 1

                    def _pf_next():
                        _load_grp_pages(g_idx + 1)
                        _start_ver_blk(g_idx + 1, 0, nxt_sem)

                    lax.cond(g_idx + 1 < n_grps, _pf_next, lambda: None)
                    _wait_ver_blk(g_idx, 0, cur_sem)

                    m_init = jnp.full((bq_verify * g, 1), -jnp.inf, dtype=jnp.float32)
                    l_init = jnp.zeros((bq_verify * g, 1), dtype=jnp.float32)
                    acc_init = jnp.zeros((bq_verify * g, HEAD_DIM), dtype=jnp.float32)

                    for bi in range(b_ver):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_ver - 1)
                        q_st = cu_q_lens_ref[r_safe]
                        q_ln = cu_q_lens_ref[r_safe + 1] - q_st
                        kvl = jnp.where(r < n_ver, kv_lens_ref[r_safe], jnp.int32(0))
                        pref = kvl - q_ln
                        q_blk = q_tile_ref[pl.ds(q_st, bq_verify), :, :]
                        q0 = q_blk[:, 0:g, :].reshape(bq_verify * g, HEAD_DIM)
                        q1 = q_blk[:, g : 2 * g, :].reshape(bq_verify * g, HEAD_DIM)
                        q0_sum = jnp.sum(q0.astype(jnp.float32), axis=-1, keepdims=True)
                        q1_sum = jnp.sum(q1.astype(jnp.float32), axis=-1, keepdims=True)
                        qk0, qv0, qk1, qv1, meta_f32 = _unpack_pages(
                            cur_sem, n_pg_v, page_offset=bi * n_pg_v
                        )
                        if soft_cap_py is None:
                            k0_s = meta_f32[0:1, :] * sm_scale_log2e_f32
                            k1_s = meta_f32[2:3, :] * sm_scale_log2e_f32
                            k0_m = meta_f32[4:5, :] * sm_scale_log2e_f32
                            k1_m = meta_f32[6:7, :] * sm_scale_log2e_f32
                        else:
                            k0_s = meta_f32[0:1, :]
                            k1_s = meta_f32[2:3, :]
                            k0_m = meta_f32[4:5, :]
                            k1_m = meta_f32[6:7, :]
                        q_pos = pref + q_iota_vg
                        vm = (k_iota_v < kvl) & (k_iota_v <= q_pos)
                        _, l0, acc0 = _flash_step_head(
                            q0, q0_sum, qk0, qv0, k0_s, meta_f32[1:2, :],
                            k0_m, meta_f32[5:6, :], vm, m_init, l_init, acc_init,
                        )
                        _, l1, acc1 = _flash_step_head(
                            q1, q1_sum, qk1, qv1, k1_s, meta_f32[3:4, :],
                            k1_m, meta_f32[7:8, :], vm, m_init, l_init, acc_init,
                        )
                        o0 = (acc0 / jnp.maximum(l0, 1e-12)).astype(jnp.bfloat16)
                        o1 = (acc1 / jnp.maximum(l1, 1e-12)).astype(jnp.bfloat16)
                        lax.cond(
                            r < n_ver,
                            lambda qs_=q_st, ql_=q_ln, o0_=o0, o1_=o1: _store_ver_out(
                                qs_, ql_, o0_, o1_
                            ),
                            lambda: None,
                        )
                    return nxt_sem

                def _multi_blk_ver():
                    for bi in range(b_ver):
                        b_off = bi * bq_verify
                        m_dec_ref[b_off : b_off + bq_verify, :, :] = jnp.full(
                            (bq_verify, num_q_heads, HEAD_DIM), -jnp.inf, dtype=jnp.float32
                        )
                        l_dec_ref[b_off : b_off + bq_verify, :, :] = jnp.zeros(
                            (bq_verify, num_q_heads, HEAD_DIM), dtype=jnp.float32
                        )
                        acc_dec_ref[b_off : b_off + bq_verify, :, :] = jnp.zeros(
                            (bq_verify, num_q_heads, HEAD_DIM), dtype=jnp.float32
                        )

                    def _blk_body(blk_i, sem_c):
                        nxt_sem = sem_c ^ 1
                        has_nxt_blk = (blk_i + 1) < n_blks_g
                        has_nxt_grp = (g_idx + 1) < n_grps

                        def _pf_next_grp():
                            def _do_pf():
                                _load_grp_pages(g_idx + 1)
                                _start_ver_blk(g_idx + 1, 0, nxt_sem)

                            lax.cond(has_nxt_grp, _do_pf, lambda: None)

                        lax.cond(
                            has_nxt_blk,
                            lambda: _start_ver_blk(g_idx, blk_i + 1, nxt_sem),
                            _pf_next_grp,
                        )
                        _wait_ver_blk(g_idx, blk_i, sem_c)
                        k_pos = blk_i * step_toks_v + k_iota_v

                        for bi in range(b_ver):
                            r = r_base + bi
                            r_safe = jnp.minimum(r, n_ver - 1)
                            b_off = bi * bq_verify
                            q_st = cu_q_lens_ref[r_safe]
                            q_ln = cu_q_lens_ref[r_safe + 1] - q_st
                            kvl = jnp.where(r < n_ver, kv_lens_ref[r_safe], jnp.int32(0))
                            pref = kvl - q_ln
                            q_blk = q_tile_ref[pl.ds(q_st, bq_verify), :, :]
                            q0 = q_blk[:, 0:g, :].reshape(bq_verify * g, HEAD_DIM)
                            q1 = q_blk[:, g : 2 * g, :].reshape(bq_verify * g, HEAD_DIM)
                            q0_sum = jnp.sum(q0.astype(jnp.float32), axis=-1, keepdims=True)
                            q1_sum = jnp.sum(q1.astype(jnp.float32), axis=-1, keepdims=True)
                            qk0, qv0, qk1, qv1, meta_f32 = _unpack_pages(
                                sem_c, n_pg_v, page_offset=bi * n_pg_v
                            )
                            if soft_cap_py is None:
                                k0_s = meta_f32[0:1, :] * sm_scale_log2e_f32
                                k1_s = meta_f32[2:3, :] * sm_scale_log2e_f32
                                k0_m = meta_f32[4:5, :] * sm_scale_log2e_f32
                                k1_m = meta_f32[6:7, :] * sm_scale_log2e_f32
                            else:
                                k0_s = meta_f32[0:1, :]
                                k1_s = meta_f32[2:3, :]
                                k0_m = meta_f32[4:5, :]
                                k1_m = meta_f32[6:7, :]
                            q_pos = pref + q_iota_vg
                            vm = (k_pos < kvl) & (k_pos <= q_pos)

                            m0_c = m_dec_ref[b_off : b_off + bq_verify, 0:g, 0:1].reshape(
                                bq_verify * g, 1
                            )
                            l0_c = l_dec_ref[b_off : b_off + bq_verify, 0:g, 0:1].reshape(
                                bq_verify * g, 1
                            )
                            acc0_c = acc_dec_ref[b_off : b_off + bq_verify, 0:g, :].reshape(
                                bq_verify * g, HEAD_DIM
                            )
                            m1_c = m_dec_ref[
                                b_off : b_off + bq_verify, g : 2 * g, 0:1
                            ].reshape(bq_verify * g, 1)
                            l1_c = l_dec_ref[
                                b_off : b_off + bq_verify, g : 2 * g, 0:1
                            ].reshape(bq_verify * g, 1)
                            acc1_c = acc_dec_ref[
                                b_off : b_off + bq_verify, g : 2 * g, :
                            ].reshape(bq_verify * g, HEAD_DIM)

                            m0_n, l0_n, acc0_n = _flash_step_head(
                                q0, q0_sum, qk0, qv0, k0_s, meta_f32[1:2, :],
                                k0_m, meta_f32[5:6, :], vm, m0_c, l0_c, acc0_c,
                            )
                            m1_n, l1_n, acc1_n = _flash_step_head(
                                q1, q1_sum, qk1, qv1, k1_s, meta_f32[3:4, :],
                                k1_m, meta_f32[7:8, :], vm, m1_c, l1_c, acc1_c,
                            )
                            m_dec_ref[b_off : b_off + bq_verify, 0:g, :] = jnp.broadcast_to(
                                m0_n.reshape(bq_verify, g, 1), (bq_verify, g, HEAD_DIM)
                            )
                            l_dec_ref[b_off : b_off + bq_verify, 0:g, :] = jnp.broadcast_to(
                                l0_n.reshape(bq_verify, g, 1), (bq_verify, g, HEAD_DIM)
                            )
                            acc_dec_ref[b_off : b_off + bq_verify, 0:g, :] = acc0_n.reshape(
                                bq_verify, g, HEAD_DIM
                            )
                            m_dec_ref[
                                b_off : b_off + bq_verify, g : 2 * g, :
                            ] = jnp.broadcast_to(
                                m1_n.reshape(bq_verify, g, 1), (bq_verify, g, HEAD_DIM)
                            )
                            l_dec_ref[
                                b_off : b_off + bq_verify, g : 2 * g, :
                            ] = jnp.broadcast_to(
                                l1_n.reshape(bq_verify, g, 1), (bq_verify, g, HEAD_DIM)
                            )
                            acc_dec_ref[
                                b_off : b_off + bq_verify, g : 2 * g, :
                            ] = acc1_n.reshape(bq_verify, g, HEAD_DIM)
                        return nxt_sem

                    end_sem = lax.fori_loop(0, n_blks_g, _blk_body, cur_sem)
                    for bi in range(b_ver):
                        r = r_base + bi
                        r_safe = jnp.minimum(r, n_ver - 1)
                        b_off = bi * bq_verify
                        q_st = cu_q_lens_ref[r_safe]
                        q_ln = cu_q_lens_ref[r_safe + 1] - q_st
                        o0 = (
                            acc_dec_ref[b_off : b_off + bq_verify, 0:g, :]
                            / jnp.maximum(
                                l_dec_ref[b_off : b_off + bq_verify, 0:g, 0:1], 1e-12
                            )
                        ).astype(jnp.bfloat16)
                        o1 = (
                            acc_dec_ref[b_off : b_off + bq_verify, g : 2 * g, :]
                            / jnp.maximum(
                                l_dec_ref[b_off : b_off + bq_verify, g : 2 * g, 0:1],
                                1e-12,
                            )
                        ).astype(jnp.bfloat16)
                        lax.cond(
                            r < n_ver,
                            lambda qs_=q_st, ql_=q_ln, o0_=o0, o1_=o1: _store_ver_out(
                                qs_, ql_, o0_, o1_
                            ),
                            lambda: None,
                        )
                    return end_sem

                return lax.cond(n_blks_g == 1, _single_blk_ver, _multi_blk_ver)

            lax.fori_loop(0, n_grps, _ver_grp_body, jnp.int32(0))

            # Write all output tokens back to HBM in ONE single DMA!
            o_all_copy = pltpu.make_async_copy(
                o_flat_vmem.at[pl.ds(0, total_toks * num_q_heads), :],
                o_flat_hbm.at[pl.ds(0, total_toks * num_q_heads), :],
                dma_sems.at[4],
            )
            o_all_copy.start()
            o_all_copy.wait()

        def _do_batched_and_rest():
            _run_pipelined_batch_decode(decode_end)
            lax.fori_loop(decode_end, total_reqs, _req_body, None)

        def _do_all_general():
            lax.fori_loop(0, total_reqs, _req_body, None)

        if has_tree_mask:
            _do_all_general()
        elif enable_batch_verify:
            def _do_non_dec():
                total_toks = cu_q_lens_ref[total_reqs]
                max_ql = lax.fori_loop(
                    0,
                    total_reqs,
                    lambda ri, acc: jnp.maximum(
                        acc, cu_q_lens_ref[ri + 1] - cu_q_lens_ref[ri]
                    ),
                    jnp.int32(0),
                )
                can_batch_ver = (
                    (decode_end == 0)
                    & (total_reqs >= 2)
                    & (total_toks > 0)
                    & (total_toks <= q_tile_cap - bq_verify)
                    & (max_ql >= 1)
                    & (max_ql <= bq_verify)
                )
                lax.cond(
                    can_batch_ver,
                    lambda: _run_pipelined_batch_verify(total_reqs, total_toks),
                    _do_all_general,
                )

            lax.cond(use_batch_dec, _do_batched_and_rest, _do_non_dec)
        else:
            lax.cond(use_batch_dec, _do_batched_and_rest, _do_all_general)

    if use_hbm_page_indices:
        return _kernel_impl

    def _kernel_smem(
        kv_lens_ref,
        page_indices_ref,
        cu_q_lens_ref,
        distribution_ref,
        tree_bits_ref,
        tree_depths_ref,
        q_hbm_ref,
        new_packed_hbm_ref,
        new_meta_hbm_ref,
        kv_cache_hbm_ref,
        o_hbm_ref,
        updated_kv_hbm_ref,
        page_x2_ref,
        upd_page_x2_ref,
        src_data_ref,
        src_meta_ref,
        q_tile_ref,
        o_tile_ref,
        acc_dec_ref,
        m_dec_ref,
        l_dec_ref,
        dma_sems,
    ):
        return _kernel_impl(
            kv_lens_ref,
            page_indices_ref,
            cu_q_lens_ref,
            distribution_ref,
            tree_bits_ref,
            tree_depths_ref,
            q_hbm_ref,
            new_packed_hbm_ref,
            new_meta_hbm_ref,
            None,
            kv_cache_hbm_ref,
            o_hbm_ref,
            updated_kv_hbm_ref,
            page_x2_ref,
            upd_page_x2_ref,
            src_data_ref,
            src_meta_ref,
            q_tile_ref,
            o_tile_ref,
            acc_dec_ref,
            m_dec_ref,
            l_dec_ref,
            None,
            dma_sems,
        )

    return _kernel_smem


def int4_global_ragged_paged_attention(
    queries: jax.Array,             # [M, 32, 128] bf16
    keys: jax.Array,                # [M, 2, 128] bf16
    values: jax.Array,              # [M, 2, 128] bf16
    kv_cache: jax.Array,            # [num_pages, 136, 1, 1, 128] int16
    kv_lens: jax.Array,             # [max_reqs] int32
    page_indices: jax.Array,        # [max_reqs * pages_per_seq] int32
    cu_q_lens: jax.Array,           # [max_reqs + 1] int32
    distribution: jax.Array,        # [3] int32
    tree_ancestor_bits: jax.Array | None = None,  # [max_reqs * tree_size] int32
    tree_depths: jax.Array | None = None,         # [max_reqs * tree_size] int32
    *,
    sm_scale: float = 1.0,
    soft_cap: float | None = None,
    skip_kv_update: bool = False,
    bq_prefill: int = 32,
    bkv_pages: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run Per-Token Asymmetric INT4 Global Paged Attention on TPU."""
    m, num_q_heads, head_dim = queries.shape
    num_pages = kv_cache.shape[0]
    kv_3d = kv_cache.reshape(num_pages, PAGE_ROWS, HEAD_DIM)

    # Pad queries along M by bq_prefill so tail Q tiles never read past HBM end.
    m_q_pad = m + bq_prefill
    q_padded = jnp.pad(queries.astype(jnp.bfloat16), ((0, bq_prefill), (0, 0), (0, 0)))

    if skip_kv_update:
        new_packed = jnp.zeros((PAGE_SIZE, HEAD_DIM), dtype=jnp.int16)
        new_meta = jnp.zeros((META_ROWS, PAGE_SIZE), dtype=jnp.int16)
    else:
        new_packed, new_meta = quantize_and_pack_int4_kv(keys, values)

    has_tree = tree_ancestor_bits is not None
    if bkv_pages is None:
        if bq_prefill >= 64:
            bkv_pages = 16
        else:
            bkv_pages = 4
    t_bits = (
        tree_ancestor_bits.reshape(-1).astype(jnp.int32)
        if has_tree
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    t_depths = (
        tree_depths.reshape(-1).astype(jnp.int32)
        if tree_depths is not None
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    # Keep page_indices in HBM when [max_reqs * pages_per_seq] int32 exceeds
    # 512 KiB (e.g. 512K context with max_num_seqs=128 -> 2 MiB) so TPU v6e's
    # 1 MiB SMEM never overflows. Active rows are DMA'd on demand into a small
    # double-buffered [2, 8 * pages_per_seq] SMEM scratch.
    max_reqs = int(kv_lens.shape[0])
    use_hbm_page_indices = int(page_indices.size) * 4 > 512 * 1024
    pages_per_seq_pad = 0
    if use_hbm_page_indices:
        bt_2d = page_indices.reshape(max_reqs, -1).astype(jnp.int32)
        raw_pps = int(bt_2d.shape[1])
        pages_per_seq_pad = ((raw_pps + 127) // 128) * 128
        max_reqs_pad = ((max_reqs + 7) // 8) * 8
        if max_reqs_pad > max_reqs or pages_per_seq_pad > raw_pps:
            bt_2d_pad = jnp.pad(
                bt_2d,
                ((0, max_reqs_pad - max_reqs), (0, pages_per_seq_pad - raw_pps)),
                constant_values=0,
            )
        else:
            bt_2d_pad = bt_2d
        page_indices_hbm = bt_2d_pad.reshape(-1)
        last_p = jnp.clip(
            (jnp.maximum(kv_lens.astype(jnp.int32), 1) - 1) // PAGE_SIZE,
            0,
            raw_pps - 1,
        )
        smem_page_arg = bt_2d[jnp.arange(max_reqs, dtype=jnp.int32), last_p]
    else:
        page_indices_hbm = None
        smem_page_arg = page_indices.reshape(-1).astype(jnp.int32)

    enable_batch_verify = (not has_tree) and (m <= 256)
    bq_verify = 8
    kernel = _make_int4_global_rpa_kernel(
        num_q_heads=num_q_heads,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        has_tree_mask=has_tree,
        skip_kv_update=skip_kv_update,
        bq_prefill=bq_prefill,
        bkv_pages=bkv_pages,
        use_hbm_page_indices=use_hbm_page_indices,
        pages_per_seq_static=pages_per_seq_pad,
        enable_batch_verify=enable_batch_verify,
        bq_verify=bq_verify,
    )

    out_shape = (
        jax.ShapeDtypeStruct((m_q_pad, num_q_heads, head_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_pages, PAGE_ROWS, HEAD_DIM), jnp.int16),
    )

    if enable_batch_verify:
        q_tile_cap = max(bq_prefill, m) + bq_verify
        acc_rows = 8 * bq_verify
    else:
        q_tile_cap = max(bq_prefill, min(m, PAGE_SIZE)) if not has_tree else bq_prefill
        acc_rows = 8
    page_buf_pages = (
        max(bkv_pages, 8 * min(bkv_pages, 4), 16 if enable_batch_verify else 0)
        if not has_tree
        else bkv_pages
    )
    base_scratch = (
        pltpu.VMEM((2, page_buf_pages * PAGE_ROWS, HEAD_DIM), jnp.int16),
        pltpu.VMEM((2, PAGE_ROWS, HEAD_DIM), jnp.int16),
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int16),
        pltpu.VMEM((2, META_ROWS, PAGE_SIZE), jnp.int16),
        pltpu.VMEM((q_tile_cap, num_q_heads, head_dim), jnp.bfloat16),
        pltpu.VMEM((q_tile_cap, num_q_heads, head_dim), jnp.bfloat16),
        pltpu.VMEM((acc_rows, num_q_heads, head_dim), jnp.float32),
        pltpu.VMEM((acc_rows, num_q_heads, head_dim), jnp.float32),
        pltpu.VMEM((acc_rows, num_q_heads, head_dim), jnp.float32),
    )
    if use_hbm_page_indices:
        scratch_shapes = base_scratch + (
            pltpu.SMEM((2, 8 * pages_per_seq_pad), jnp.int32),
            pltpu.SemaphoreType.DMA((7,)),
        )
        in_specs = [
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
        ]
        aliases = {10: 1}
        call_args = (
            kv_lens.astype(jnp.int32),
            smem_page_arg,
            cu_q_lens.astype(jnp.int32),
            distribution.astype(jnp.int32),
            t_bits,
            t_depths,
            q_padded,
            new_packed,
            new_meta,
            page_indices_hbm,
            kv_3d,
        )
    else:
        scratch_shapes = base_scratch + (pltpu.SemaphoreType.DMA((6,)),)
        in_specs = [
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
        ]
        aliases = {9: 1}
        call_args = (
            kv_lens.astype(jnp.int32),
            smem_page_arg,
            cu_q_lens.astype(jnp.int32),
            distribution.astype(jnp.int32),
            t_bits,
            t_depths,
            q_padded,
            new_packed,
            new_meta,
            kv_3d,
        )

    vmem_bytes = (
        64 * 1024 * 1024
        if (q_tile_cap >= 128 or bkv_pages >= 8 or page_buf_pages >= 16)
        else 16 * 1024 * 1024
    )
    out_padded, updated_kv_3d = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            in_specs=in_specs,
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            scratch_shapes=scratch_shapes,
            grid=(),
        ),
        out_shape=out_shape,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes,
        ),
    )(*call_args)

    return out_padded[:m], updated_kv_3d.reshape(num_pages, PAGE_ROWS, 1, 1, HEAD_DIM)
