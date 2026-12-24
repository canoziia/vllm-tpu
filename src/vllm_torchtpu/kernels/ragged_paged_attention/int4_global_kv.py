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
):
    num_kv_heads = 2
    g = num_q_heads // num_kv_heads  # 16 for Muse Glimmer 1.5
    mask_val_py = float(DEFAULT_MASK_VALUE)
    log2e_py = 1.4426950408889634
    sm_scale_py = float(sm_scale)
    sm_scale_log2e_py = float(sm_scale) * log2e_py
    soft_cap_py = float(soft_cap) if soft_cap is not None else None

    def _kernel(
        # Scalar prefetched in SMEM
        kv_lens_ref,            # [max_reqs] int32
        page_indices_ref,       # [max_reqs * pages_per_seq] int32
        cu_q_lens_ref,          # [max_reqs + 1] int32
        distribution_ref,       # [3] int32
        tree_bits_ref,          # [max_reqs * tree_size] int32 (or dummy [1])
        tree_depths_ref,        # [max_reqs * tree_size] int32 (or dummy [1])
        # HBM refs
        q_hbm_ref,              # [M_q_pad, 2, 16, 128] bf16 (reshaped as [M_q_pad * 2, 16, 128] -> [M_q_pad, 32, 128])
        new_packed_hbm_ref,     # [M_pad, 128] int16
        new_meta_hbm_ref,       # [8, M_pad] int16
        kv_cache_hbm_ref,       # [num_pages, 136, 128] int16 (aliased)
        # Outputs (HBM)
        o_hbm_ref,              # [M_q_pad, 32, 128] bf16
        updated_kv_hbm_ref,     # [num_pages, 136, 128] int16 (aliased with kv_cache_hbm_ref)
        # VMEM scratch
        page_x2_ref,            # [2, 136, 128] int16 (double-buffered read)
        upd_page_ref,           # [136, 128] int16 (RMW page update buffer)
        src_data_ref,           # [2, 128, 128] int16 (chunk0, chunk1 for update)
        src_meta_ref,           # [2, 8, 128] int16
        q_tile_ref,             # [bq_prefill, 32, 128] bf16
        o_tile_ref,             # [bq_prefill, 32, 128] bf16
        # Semaphores
        dma_sems,               # [4] DMA semaphores
    ):
        pages_per_seq = page_indices_ref.shape[0] // kv_lens_ref.shape[0]
        num_src_chunks = new_packed_hbm_ref.shape[0] // PAGE_SIZE
        total_reqs = distribution_ref[2]
        tree_size = (
            tree_bits_ref.shape[0] // kv_lens_ref.shape[0] if has_tree_mask else 1
        )
        mask_val = jnp.float32(mask_val_py)
        sm_scale_f32 = jnp.float32(sm_scale_py)
        sm_scale_log2e_f32 = jnp.float32(sm_scale_log2e_py)
        log2e_f32 = jnp.float32(log2e_py)

        # Indices for VREG masks
        row_iota = lax.broadcasted_iota(jnp.int32, (PAGE_SIZE, HEAD_DIM), 0)
        lane_iota_meta = lax.broadcasted_iota(jnp.int32, (META_ROWS, PAGE_SIZE), 1)
        k_iota_128 = lax.broadcasted_iota(jnp.int32, (1, PAGE_SIZE), 1)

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
                phys_page = page_indices_ref[req_idx * pages_per_seq + p]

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
            q_k_mat,     # [128, 128] bf16 (uint4 values as bf16)
            q_v_mat,     # [128, 128] bf16
            k_scale_1d,  # [1, 128] f32
            v_scale_1d,  # [1, 128] f32
            k_min_1d,    # [1, 128] f32
            v_min_1d,    # [1, 128] f32
            valid_mask,  # [B, 128] bool
            m_prev,      # [B, 1] f32
            l_prev,      # [B, 1] f32
            acc_prev,    # [B, 128] f32
        ):
            # S = ((Q @ q_k^T) * k_scale + q_sum * k_min) * sm_scale
            qk_raw = lax.dot_general(
                q_mat,
                q_k_mat,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # [B, 128]
            if soft_cap_py is not None:
                s = (qk_raw * k_scale_1d + q_sum * k_min_1d) * sm_scale_f32
                s = jnp.tanh(s / jnp.float32(soft_cap_py)) * (
                    jnp.float32(soft_cap_py) * log2e_f32
                )
            else:
                s = (qk_raw * k_scale_1d + q_sum * k_min_1d) * sm_scale_log2e_f32
            s = jnp.where(valid_mask, s, mask_val)

            m_curr = jnp.maximum(m_prev, jnp.max(s, axis=-1, keepdims=True))
            p = jnp.exp2(s - m_curr)
            p = jnp.where(valid_mask, p, jnp.float32(0.0))
            alpha = jnp.exp2(m_prev - m_curr)
            l_new = l_prev * alpha + jnp.sum(p, axis=-1, keepdims=True)

            # O_tile = (P * v_scale) @ q_v + sum(P * v_min, axis=-1, keepdims=True)
            p_vs = (p * v_scale_1d).astype(jnp.bfloat16)
            pv = lax.dot_general(
                p_vs,
                q_v_mat,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            p_vm = jnp.sum(p * v_min_1d, axis=-1, keepdims=True)
            acc_new = acc_prev * alpha + pv + p_vm
            return m_curr, l_new, acc_new

        def _unpack_page(sem_idx):
            # Use signed int32 (NOT uint32!) so int32->float32 lowers to a single
            # hardware VCVT instruction instead of 6-op unsigned emulation.
            # Masking with & 0xF clears the sign bit so values are exact [0..15].
            data_i32 = page_x2_ref[sem_idx, 0:PAGE_SIZE, :].astype(jnp.int32)
            meta_f32 = pltpu.bitcast(
                page_x2_ref[sem_idx, PAGE_SIZE:PAGE_ROWS, :], jnp.bfloat16
            ).astype(jnp.float32)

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
            b_rows = bq_static * g
            prefix_len = kv_len - q_len
            num_pages = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE

            # Load Q tile [bq_static, 32, 128] via aligned copy when possible;
            # q_hbm_ref has shape [M_q_pad, 32, 128], reshape to [M_q_pad * 32, 128]
            # where 32 is a multiple of 8! So ANY token index q_start_tile is
            # 32-row aligned along axis 0!
            q_flat_hbm = q_hbm_ref.reshape(q_hbm_ref.shape[0] * num_q_heads, HEAD_DIM)
            q_flat_vmem = q_tile_ref.reshape(bq_prefill * num_q_heads, HEAD_DIM)
            q_copy = pltpu.make_async_copy(
                q_flat_hbm.at[pl.ds(q_start_tile * num_q_heads, bq_static * num_q_heads), :],
                q_flat_vmem.at[0 : bq_static * num_q_heads, :],
                dma_sems.at[2],
            )
            q_copy.start()

            # Start prefetching page 0 immediately while Q loads!
            p0_phys = page_indices_ref[req_idx * pages_per_seq + 0]
            p0_copy = pltpu.make_async_copy(
                updated_kv_hbm_ref.at[p0_phys, :, :],
                page_x2_ref.at[0],
                dma_sems.at[0],
            )
            p0_copy.start()
            q_copy.wait()

            # Split Q into head 0 [bq_static * 16, 128] and head 1 [bq_static * 16, 128]
            q_3d = q_tile_ref[0:bq_static, :, :]  # [bq_static, 32, 128]
            q0 = q_3d[:, 0:g, :].reshape(b_rows, HEAD_DIM)
            q1 = q_3d[:, g : 2 * g, :].reshape(b_rows, HEAD_DIM)
            q0_sum = jnp.sum(q0.astype(jnp.float32), axis=-1, keepdims=True)
            q1_sum = jnp.sum(q1.astype(jnp.float32), axis=-1, keepdims=True)

            # Query position per row [b_rows, 1]
            q_row_tok = lax.broadcasted_iota(jnp.int32, (b_rows, 1), 0) // g
            q_local = q_offset_in_req + q_row_tok
            q_pos = prefix_len + q_local

            if has_tree_mask and not is_decode:
                # Gather tree_ancestor_bits [b_rows, 1] uint32 from SMEM
                q_local_clamped = jnp.minimum(q_local, tree_size - 1)
                # Build row-wise bitmask from SMEM scalars via simple indexed table:
                # tree_size <= 32, bq_static <= 32 -> direct scalar lookup per token row.
                bits_rows = []
                for ti in range(bq_static):
                    ql_i = jnp.minimum(q_offset_in_req + ti, tree_size - 1)
                    b_i = tree_bits_ref[req_idx * tree_size + ql_i].astype(jnp.uint32)
                    bits_rows.append(jnp.full((g, 1), b_i, dtype=jnp.uint32))
                q_tree_bits = jnp.concatenate(bits_rows, axis=0)  # [b_rows, 1]
            else:
                q_tree_bits = None

            m0 = jnp.full((b_rows, 1), -jnp.inf, dtype=jnp.float32)
            l0 = jnp.zeros((b_rows, 1), dtype=jnp.float32)
            acc0 = jnp.zeros((b_rows, HEAD_DIM), dtype=jnp.float32)
            m1 = jnp.full((b_rows, 1), -jnp.inf, dtype=jnp.float32)
            l1 = jnp.zeros((b_rows, 1), dtype=jnp.float32)
            acc1 = jnp.zeros((b_rows, HEAD_DIM), dtype=jnp.float32)

            # Max valid page for this Q tile (causal skipping!)
            max_q_pos_tile = prefix_len + jnp.minimum(
                q_offset_in_req + bq_act - 1, q_len - 1
            )
            max_pages_tile = (
                num_pages
                if has_tree_mask
                else jnp.minimum(num_pages, (max_q_pos_tile // PAGE_SIZE) + 1)
            )

            def _page_body(p_idx, carry):
                m0_c, l0_c, acc0_c, m1_c, l1_c, acc1_c = carry
                cur_sem = p_idx & 1
                nxt_sem = cur_sem ^ 1
                has_nxt = (p_idx + 1) < max_pages_tile

                def _start_nxt():
                    nxt_phys = page_indices_ref[req_idx * pages_per_seq + (p_idx + 1)]
                    pltpu.make_async_copy(
                        updated_kv_hbm_ref.at[nxt_phys, :, :],
                        page_x2_ref.at[nxt_sem],
                        dma_sems.at[nxt_sem],
                    ).start()

                lax.cond(has_nxt, _start_nxt, lambda: None)

                # Wait for current page DMA (we re-create handle to wait on cur_sem)
                cur_phys = page_indices_ref[req_idx * pages_per_seq + p_idx]
                pltpu.make_async_copy(
                    updated_kv_hbm_ref.at[cur_phys, :, :],
                    page_x2_ref.at[cur_sem],
                    dma_sems.at[cur_sem],
                ).wait()

                qk0, qv0, qk1, qv1, meta_f32 = _unpack_page(cur_sem)
                k0_s = meta_f32[0:1, :]
                v0_s = meta_f32[1:2, :]
                k1_s = meta_f32[2:3, :]
                v1_s = meta_f32[3:4, :]
                k0_m = meta_f32[4:5, :]
                v0_m = meta_f32[5:6, :]
                k1_m = meta_f32[6:7, :]
                v1_m = meta_f32[7:8, :]

                k_pos = p_idx * PAGE_SIZE + k_iota_128  # [1, 128]
                if has_tree_mask and not is_decode:
                    k_local = k_pos - prefix_len
                    in_prefix = k_pos < prefix_len
                    in_tree = (k_local >= 0) & (k_local < q_len)
                    k_local_safe = jnp.where(in_tree, k_local, 0).astype(jnp.uint32)
                    bit_on = ((q_tree_bits >> k_local_safe) & jnp.uint32(1)) != 0
                    valid_mask = in_prefix | (in_tree & bit_on)
                else:
                    valid_mask = (k_pos <= q_pos) & (k_pos < kv_len)

                m0_c, l0_c, acc0_c = _flash_step_head(
                    q0, q0_sum, qk0, qv0, k0_s, v0_s, k0_m, v0_m,
                    valid_mask, m0_c, l0_c, acc0_c,
                )
                m1_c, l1_c, acc1_c = _flash_step_head(
                    q1, q1_sum, qk1, qv1, k1_s, v1_s, k1_m, v1_m,
                    valid_mask, m1_c, l1_c, acc1_c,
                )
                return m0_c, l0_c, acc0_c, m1_c, l1_c, acc1_c

            m0, l0, acc0, m1, l1, acc1 = lax.fori_loop(
                0,
                max_pages_tile,
                _page_body,
                (m0, l0, acc0, m1, l1, acc1),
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
            o_flat_vmem = o_tile_ref.reshape(bq_prefill * num_q_heads, HEAD_DIM)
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
                    phys_page = page_indices_ref[req_idx * pages_per_seq + 0]
                    dst_lo = kv_len - 1
                    chunk0 = q_start // PAGE_SIZE
                    src_off = q_start - chunk0 * PAGE_SIZE

                    # Overlap Q load + existing page load + new token chunk load
                    q_flat_hbm = q_hbm_ref.reshape(
                        q_hbm_ref.shape[0] * num_q_heads, HEAD_DIM
                    )
                    q_flat_vmem = q_tile_ref.reshape(
                        bq_prefill * num_q_heads, HEAD_DIM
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

                    _, l0, acc0 = _flash_step_head(
                        q0, q0_sum, qk0, qv0,
                        meta_f32[0:1, :], meta_f32[1:2, :],
                        meta_f32[4:5, :], meta_f32[5:6, :],
                        valid_mask, m_init, l_init, acc_init,
                    )
                    _, l1, acc1 = _flash_step_head(
                        q1, q1_sum, qk1, qv1,
                        meta_f32[2:3, :], meta_f32[3:4, :],
                        meta_f32[6:7, :], meta_f32[7:8, :],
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
                        bq_prefill * num_q_heads, HEAD_DIM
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

        lax.fori_loop(0, total_reqs, _req_body, None)

    return _kernel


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
) -> tuple[jax.Array, jax.Array]:
    """Run Per-Token Asymmetric INT4 Global Paged Attention on TPU."""
    m, num_q_heads, head_dim = queries.shape
    num_pages = kv_cache.shape[0]
    kv_3d = kv_cache.reshape(num_pages, PAGE_ROWS, HEAD_DIM)

    # Pad queries along M by bq_prefill so tail Q tiles never read past HBM end.
    m_q_pad = m + bq_prefill
    q_padded = jnp.pad(queries.astype(jnp.bfloat16), ((0, bq_prefill), (0, 0), (0, 0)))

    new_packed, new_meta = quantize_and_pack_int4_kv(keys, values)

    has_tree = tree_ancestor_bits is not None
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

    kernel = _make_int4_global_rpa_kernel(
        num_q_heads=num_q_heads,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        has_tree_mask=has_tree,
        skip_kv_update=skip_kv_update,
        bq_prefill=bq_prefill,
    )

    out_shape = (
        jax.ShapeDtypeStruct((m_q_pad, num_q_heads, head_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_pages, PAGE_ROWS, HEAD_DIM), jnp.int16),
    )

    scratch_shapes = (
        pltpu.VMEM((2, PAGE_ROWS, HEAD_DIM), jnp.int16),
        pltpu.VMEM((PAGE_ROWS, HEAD_DIM), jnp.int16),
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int16),
        pltpu.VMEM((2, META_ROWS, PAGE_SIZE), jnp.int16),
        pltpu.VMEM((bq_prefill, num_q_heads, head_dim), jnp.bfloat16),
        pltpu.VMEM((bq_prefill, num_q_heads, head_dim), jnp.bfloat16),
        pltpu.SemaphoreType.DMA((4,)),
    )

    out_padded, updated_kv_3d = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            scratch_shapes=scratch_shapes,
            grid=(),
        ),
        out_shape=out_shape,
        input_output_aliases={9: 1},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=16 * 1024 * 1024,
        ),
    )(
        kv_lens.astype(jnp.int32),
        page_indices.reshape(-1).astype(jnp.int32),
        cu_q_lens.astype(jnp.int32),
        distribution.astype(jnp.int32),
        t_bits,
        t_depths,
        q_padded,
        new_packed,
        new_meta,
        kv_3d,
    )

    return out_padded[:m], updated_kv_3d.reshape(num_pages, PAGE_ROWS, 1, 1, HEAD_DIM)
