# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vllm-tpu contributors
"""Tree-DFlash2 (Diffusion Draft Tree) builder, ancestor bitmask packer,
and exact greedy tree verifier for Google TPU.

DFlash2 produces per-step top-K candidates ``candidate_ids [R, N, K]`` and
Markov transition edge scores ``edges [R, N, K, K]`` in a single parallel
drafter forward pass (~1.1 ms on TPU v6e-1).

Instead of walking only a single linear chain (length N <= 15), Tree-DFlash2
expands a strictly spine-preserving candidate tree of ``tree_size <= 32`` nodes:

  - Node 0: root anchor token (depth 0, parent -1)
  - Nodes 1..spine_len: exact greedy linear DFlash2 chain (guaranteed >= linear)
  - Nodes spine_len+1..tree_size-1: top-probability shallow branches (depths 1..4)

Because the full greedy linear chain occupies slots 0..spine_len, Tree-DFlash2
is mathematically guaranteed to accept at least as many tokens as linear DFlash2
on every step, and needs zero KV-cache compaction whenever the spine wins.

The [R, T, T] ancestor mask packs into a uint32 bitmask [R, T] (128 bytes/seq
in SMEM) consumed directly by the single-pass Pallas tree-masked RPA kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class DraftTreeBatch:
    """Static-shape candidate tree batch for TPU XLA execution."""

    # [R, M] token IDs for every tree node (slot 0 = root anchor).
    token_ids: torch.Tensor
    # [R, M] parent index in [0..M-1] (-1 for root slot 0).
    parent_idx: torch.Tensor
    # [R, M] depth offset from root anchor (0 for root, 1..N for drafts).
    depth: torch.Tensor
    # [R, M, M] boolean ancestor attention mask (True iff col is ancestor or self).
    attn_mask: torch.Tensor | None = None
    # [R, M] int32 bitmask (bit j == 1 iff node j is ancestor/self of node i; M <= 32).
    ancestor_bits: torch.Tensor | None = None
    # [R, N] best linear chain extracted from the tree (fallback / adaptive conf).
    linear_draft_ids: torch.Tensor | None = None
    # [R, N] per-step marginal survival confidence for adaptive verification.
    linear_confidences: torch.Tensor | None = None

    @property
    def ancestor_mask(self) -> torch.Tensor | None:
        return self.attn_mask


def build_tree_ancestor_mask(parent_idx: torch.Tensor) -> torch.Tensor:
    """Compute exact boolean transitive closure ancestor mask [R, M, M].

    Pure vectorized TPU ops: 4 boolean matrix squarings cover max depth <= 15.
    """
    r, m = parent_idx.shape
    device = parent_idx.device
    eye = torch.eye(m, dtype=torch.bool, device=device).unsqueeze(0).expand(r, -1, -1)
    safe_parent = parent_idx.clamp(min=0)
    has_parent = parent_idx >= 0

    adj = eye.clone()
    row_idx = torch.arange(m, device=device).unsqueeze(0).expand(r, -1)
    batch_idx = torch.arange(r, device=device).unsqueeze(1).expand(-1, m)
    adj[batch_idx, row_idx, safe_parent] = (
        adj[batch_idx, row_idx, safe_parent] | has_parent
    )

    # Transitive closure via 4 boolean matmul squarings (2^4 = 16 > max_depth=15).
    reach = adj.to(torch.float32)
    for _ in range(4):
        reach = (torch.bmm(reach, reach) > 0).to(torch.float32)
    return reach > 0


def pack_tree_ancestor_bits(attn_mask: torch.Tensor) -> torch.Tensor:
    """Pack [R, T, T] boolean ancestor mask (T <= 32) into int32 [R, T] bitmask.

    Bit j of entry [r, i] is 1 iff node j is an ancestor of (or equal to) node i.
    Bit 31 wraps cleanly through int64 -> int32 and is bitcast to uint32 in JAX.
    """
    _, t, _ = attn_mask.shape
    if t > 32:
        raise ValueError(f"uint32 tree bitmask supports tree_size <= 32, got {t}")
    shifts = torch.arange(t, device=attn_mask.device, dtype=torch.int64)
    bits_i64 = (attn_mask.to(torch.int64) << shifts[None, None, :]).sum(dim=-1)
    return bits_i64.to(torch.int32)


def _branch_allocation(extra_budget: int, max_branch_depth: int) -> tuple[int, ...]:
    """Allocate ``extra_budget`` non-spine branch nodes across shallow depths.

    For the default T=32 (1 root + 15 spine + 16 branches), allocates
    ``(4, 6, 4, 2)`` at depths 1..4 so depth-1 has 5 candidates (1 spine + 4 alt),
    depth-2 has 7, depth-3 has 5, and depth-4 has 3.
    """
    if extra_budget <= 0 or max_branch_depth <= 0:
        return ()
    if extra_budget == 16 and max_branch_depth >= 4:
        return (4, 6, 4, 2)
    weights = [4, 6, 4, 2, 1, 1][:max_branch_depth]
    alloc = [0] * len(weights)
    rem = extra_budget
    # Proportional pass followed by round-robin remainder placement.
    total_w = sum(weights)
    for d, w in enumerate(weights):
        share = min(rem, (extra_budget * w) // total_w)
        alloc[d] = share
        rem -= share
    idx = 0
    while rem > 0:
        d = idx % len(alloc)
        alloc[d] += 1
        rem -= 1
        idx += 1
    while alloc and alloc[-1] == 0:
        alloc.pop()
    return tuple(alloc)


def build_dflash2_tree(
    edges: torch.Tensor,
    candidate_ids: torch.Tensor,
    anchor_ids: torch.Tensor,
    tree_size: int = 32,
    branch_schedule: tuple[int, ...] | None = None,
) -> DraftTreeBatch:
    """Build a TPU-traceable strictly spine-preserving draft tree from DFlash2 edges.

    Layout:
      - Slot 0: root anchor (depth 0, parent -1)
      - Slots 1..spine_len: exact greedy linear DFlash2 chain (depths 1..spine_len)
      - Slots spine_len+1..tree_size-1: highest-probability shallow branches

    Args:
        edges: FP32 ``[R, N, K, K]`` transition scores from CandidateSelector.
        candidate_ids: ``[R, N, K]`` candidate token IDs per draft step.
        anchor_ids: ``[R]`` root anchor token IDs.
        tree_size: Total tree nodes including root anchor (default 32, max 32 for
            single-pass uint32 Pallas tree RPA).
        branch_schedule: Optional explicit per-depth counts of *extra* (non-spine)
            branch nodes summing to ``tree_size - 1 - spine_len``.

    Returns:
        DraftTreeBatch with static shapes suitable for ``torch.compile(backend="tpu")``.
    """
    num_reqs, num_steps, top_k = candidate_ids.shape
    device = candidate_ids.device
    log_probs = F.log_softmax(edges.float(), dim=-1)  # [R, N, K, K]
    probs = torch.exp(log_probs)

    # 1. Exact greedy linear chain (matches selector_walk bit-for-bit).
    prev = torch.zeros(num_reqs, 1, 1, dtype=torch.long, device=device)
    lin_tokens: list[torch.Tensor] = []
    lin_confs: list[torch.Tensor] = []
    lin_cand_indices: list[torch.Tensor] = []
    lin_cum_scores: list[torch.Tensor] = []
    cum_lp = torch.zeros((num_reqs, 1), dtype=torch.float32, device=device)

    for s in range(num_steps):
        row_lp = log_probs[:, s].gather(1, prev.expand(-1, 1, top_k)).squeeze(1)
        row_p = probs[:, s].gather(1, prev.expand(-1, 1, top_k)).squeeze(1)
        best_lp, idx = row_lp.max(dim=-1, keepdim=True)
        cum_lp = cum_lp + best_lp
        lin_tokens.append(candidate_ids[:, s].gather(1, idx))
        lin_confs.append(row_p.gather(1, idx))
        lin_cand_indices.append(idx)
        lin_cum_scores.append(cum_lp)
        prev = idx[:, :, None]

    linear_draft_ids = torch.cat(lin_tokens, dim=1)  # [R, N]
    linear_confidences = torch.cat(lin_confs, dim=1)  # [R, N]

    budget = max(1, tree_size - 1)
    if branch_schedule is not None:
        extra_sched = tuple(w for w in branch_schedule if w > 0)
        extra_total = sum(extra_sched)
        spine_len = max(1, min(num_steps, budget - extra_total))
    elif budget > num_steps:
        # Expanded budget (e.g. T=32, budget=31 > N=15): preserve ALL N linear
        # spine nodes and invest all remaining slots (16 for T=32) in shallow
        # high-probability branches.
        spine_len = num_steps
        extra_sched = _branch_allocation(budget - spine_len, min(num_steps, 4))
    else:
        # Compact budget (e.g. T=16): keep a deep 9-step linear spine plus
        # shallow depth-1..3 branches.
        spine_len = min(num_steps, max(1, (budget * 3) // 5))
        extra_sched = _branch_allocation(budget - spine_len, min(spine_len, 3))

    # 2. Place root (slot 0) + contiguous greedy linear spine (slots 1..spine_len).
    token_chunks = [
        anchor_ids.to(candidate_ids.dtype).unsqueeze(1),
        linear_draft_ids[:, :spine_len],
    ]
    spine_parents = (
        torch.arange(0, spine_len, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(num_reqs, -1)
    )
    spine_depths = (
        torch.arange(1, spine_len + 1, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(num_reqs, -1)
    )
    parent_chunks = [
        torch.full((num_reqs, 1), -1, dtype=torch.long, device=device),
        spine_parents,
    ]
    depth_chunks = [
        torch.zeros((num_reqs, 1), dtype=torch.long, device=device),
        spine_depths,
    ]

    # 3. Expand shallow extra branches level by level while excluding the
    #    already-placed spine edge at each depth so every branch node is unique.
    #    Active beams at depth 0 = [root (slot 0, cand 0, score 0)].
    prev_scores = torch.zeros((num_reqs, 1), dtype=torch.float32, device=device)
    prev_cand_idx = torch.zeros((num_reqs, 1), dtype=torch.long, device=device)
    prev_node_ids = torch.zeros((num_reqs, 1), dtype=torch.long, device=device)
    next_slot = 1 + spine_len

    for s, extra_s in enumerate(extra_sched):
        if extra_s <= 0 or s >= num_steps:
            break
        prev_width = prev_cand_idx.shape[1]
        gather_idx = prev_cand_idx.unsqueeze(-1).expand(-1, -1, top_k)
        trans_lp = log_probs[:, s].gather(1, gather_idx)  # [R, prev_width, K]
        cand_scores = prev_scores.unsqueeze(-1) + trans_lp  # [R, prev_width, K]

        # Mask out the already-placed spine edge (beam 0 -> lin_cand_indices[s])
        # whenever this depth is on the spine.
        if s < spine_len:
            spine_c = lin_cand_indices[s]  # [R, 1]
            cand_range = torch.arange(top_k, device=device).view(1, 1, top_k)
            beam_range = torch.arange(prev_width, device=device).view(1, prev_width, 1)
            is_spine_edge = (beam_range == 0) & (cand_range == spine_c.unsqueeze(1))
            cand_scores = cand_scores.masked_fill(is_spine_edge, -1e9)

        flat_scores = cand_scores.reshape(num_reqs, prev_width * top_k)
        k_pick = min(extra_s, prev_width * top_k)
        top_scores, top_flat_idx = torch.topk(flat_scores, k=k_pick, dim=-1)
        chosen_beam = top_flat_idx // top_k  # [R, k_pick]
        chosen_cand = top_flat_idx % top_k  # [R, k_pick]

        chosen_tokens = candidate_ids[:, s].gather(1, chosen_cand)
        chosen_parents = prev_node_ids.gather(1, chosen_beam)
        chosen_depths = torch.full(
            (num_reqs, k_pick), s + 1, dtype=torch.long, device=device
        )

        token_chunks.append(chosen_tokens)
        parent_chunks.append(chosen_parents)
        depth_chunks.append(chosen_depths)

        branch_slots = (
            torch.arange(next_slot, next_slot + k_pick, dtype=torch.long, device=device)
            .unsqueeze(0)
            .expand(num_reqs, -1)
        )
        next_slot += k_pick

        # Next depth's active parent beams: [spine node at slot s+1] + [new branches].
        if s < spine_len:
            spine_slot = torch.full(
                (num_reqs, 1), s + 1, dtype=torch.long, device=device
            )
            prev_scores = torch.cat([lin_cum_scores[s], top_scores], dim=1)
            prev_cand_idx = torch.cat([lin_cand_indices[s], chosen_cand], dim=1)
            prev_node_ids = torch.cat([spine_slot, branch_slots], dim=1)
        else:
            prev_scores = top_scores
            prev_cand_idx = chosen_cand
            prev_node_ids = branch_slots

    token_ids = torch.cat(token_chunks, dim=1)
    parent_idx = torch.cat(parent_chunks, dim=1)
    depth = torch.cat(depth_chunks, dim=1)
    attn_mask = build_tree_ancestor_mask(parent_idx)
    ancestor_bits = pack_tree_ancestor_bits(attn_mask) if token_ids.shape[1] <= 32 else None

    return DraftTreeBatch(
        token_ids=token_ids,
        parent_idx=parent_idx,
        depth=depth,
        attn_mask=attn_mask,
        ancestor_bits=ancestor_bits,
        linear_draft_ids=linear_draft_ids,
        linear_confidences=linear_confidences,
    )


def verify_dflash2_tree_greedy(
    target_next_tokens: torch.Tensor,  # [R, M] argmax token predicted at each node
    tree_token_ids: torch.Tensor,  # [R, M]
    tree_parent: torch.Tensor,  # [R, M]
    max_accept_len: int = 16,
) -> tuple[list[list[int]], list[list[int]]]:
    """Exact lossless greedy tree verification.

    Walks from root node 0: at current accepted node u, if any child c of u has
    ``tree_token_ids[r, c] == target_next_tokens[r, u]``, accept c and advance
    ``u = c``; otherwise emit ``target_next_tokens[r, u]`` as the bonus token
    and stop.

    Returns:
        accepted_tokens: list of emitted token lists per request (length 1..N+1)
        accepted_nodes: list of tree node indices whose KV/hidden states belong
            to the committed path (length 1..N+1, starting with node 0)
    """
    t_next = target_next_tokens.cpu().tolist()
    t_ids = tree_token_ids.cpu().tolist()
    t_par = tree_parent.cpu().tolist()

    all_tokens: list[list[int]] = []
    all_nodes: list[list[int]] = []
    for r in range(len(t_ids)):
        m = len(t_ids[r])
        children: list[list[int]] = [[] for _ in range(m)]
        for node in range(1, m):
            p = t_par[r][node]
            if 0 <= p < m:
                children[p].append(node)

        u = 0
        emitted: list[int] = []
        nodes: list[int] = [0]
        for _ in range(max_accept_len):
            pred = t_next[r][u]
            emitted.append(pred)
            matched_child = -1
            for c in children[u]:
                if t_ids[r][c] == pred:
                    matched_child = c
                    break
            if matched_child < 0:
                break
            nodes.append(matched_child)
            u = matched_child
        all_tokens.append(emitted)
        all_nodes.append(nodes)
    return all_tokens, all_nodes


def verify_dflash2_tree_greedy_tensors(
    tree: DraftTreeBatch,
    target_next_tokens: torch.Tensor,
    invalid_token_id: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Tensor-returning wrapper around ``verify_dflash2_tree_greedy``.

    Returns:
        accepted_tokens: ``[R, M]`` int32 padded with ``invalid_token_id``
        num_accepted: ``[R]`` int32 accepted token counts (1..M)
        accepted_path_idx: ``[R, M]`` int32 winning tree node indices (0-padded)
        needs_compact: False when every request's winning path stayed strictly
            on the contiguous spine ``[0, 1, ..., L-1]`` (zero KV compaction!).
    """
    num_reqs, tree_size = tree.token_ids.shape
    all_tokens, all_nodes = verify_dflash2_tree_greedy(
        target_next_tokens=target_next_tokens,
        tree_token_ids=tree.token_ids,
        tree_parent=tree.parent_idx,
        max_accept_len=tree_size,
    )
    device = target_next_tokens.device
    tok_out = torch.full(
        (num_reqs, tree_size), invalid_token_id, dtype=torch.int32
    )
    cnt_out = torch.zeros((num_reqs,), dtype=torch.int32)
    path_out = torch.zeros((num_reqs, tree_size), dtype=torch.int32)
    needs_compact = False
    for r, (toks, nodes) in enumerate(zip(all_tokens, all_nodes, strict=True)):
        n_t = min(len(toks), tree_size)
        n_p = min(len(nodes), tree_size)
        tok_out[r, :n_t] = torch.tensor(toks[:n_t], dtype=torch.int32)
        cnt_out[r] = n_t
        path_out[r, :n_p] = torch.tensor(nodes[:n_p], dtype=torch.int32)
        if not needs_compact:
            for idx_pos, node_id in enumerate(nodes[:n_p]):
                if node_id != idx_pos:
                    needs_compact = True
                    break
    return tok_out.to(device), cnt_out.to(device), path_out.to(device), needs_compact


def verify_dflash2_tree_greedy_device(
    tree_token_ids: torch.Tensor,  # [R, T]
    tree_parent: torch.Tensor,  # [R, T]
    target_next_tokens: torch.Tensor,  # [R, T]
    invalid_token_id: int = -1,
    max_accept_len: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% on-device XLA-compilable exact lossless greedy tree verifier.

    Zero CPU/D2H synchronization so async scheduling stays fully pipelined.

    Returns:
        accepted_tokens: ``[R, T]`` int32 padded with ``invalid_token_id``
        accepted_path_idx: ``[R, max_accept_len]`` int32 winning node indices (0-padded)
    """
    num_reqs, tree_size = tree_token_ids.shape
    device = target_next_tokens.device
    t_ids = tree_token_ids.to(torch.int32)
    t_par = tree_parent.to(torch.int32)
    t_next = target_next_tokens.to(torch.int32)

    u = torch.zeros((num_reqs, 1), dtype=torch.long, device=device)
    alive = torch.ones((num_reqs, 1), dtype=torch.bool, device=device)
    inv = torch.full((num_reqs, 1), invalid_token_id, dtype=torch.int32, device=device)
    zero_idx = torch.zeros((num_reqs, 1), dtype=torch.int32, device=device)

    n_steps = min(max_accept_len, tree_size)
    tok_steps: list[torch.Tensor] = []
    path_steps: list[torch.Tensor] = [zero_idx]
    for _ in range(n_steps):
        pred = t_next.gather(1, u)
        tok_steps.append(torch.where(alive, pred, inv))
        is_match = (t_par == u.to(torch.int32)) & (t_ids == pred)
        has_match = is_match.any(dim=1, keepdim=True)
        matched_child = is_match.to(torch.int32).argmax(dim=1, keepdim=True)
        still_alive = alive & has_match
        u = torch.where(still_alive, matched_child.to(torch.long), u)
        path_steps.append(
            torch.where(still_alive, matched_child.to(torch.int32), zero_idx)
        )
        alive = still_alive

    accepted_tokens = torch.cat(tok_steps, dim=1)
    accepted_path_idx = torch.cat(path_steps[:-1], dim=1)
    if n_steps < tree_size:
        accepted_tokens = F.pad(
            accepted_tokens, (0, tree_size - n_steps), value=invalid_token_id
        )
    return accepted_tokens, accepted_path_idx


_TREE_KV_COMPACT_OP = None
_TREE_KV_COMPACT_4D_OPS: dict[tuple[tuple[int, ...], tuple[int, ...]], object] = {}


def _get_tree_kv_compact_op():
    """Return a donated in-place JAX custom op for 5D paged KV compaction.

    Donating ``kv_cache`` (arg 0) lets XLA alias the scatter in place, cutting
    52-layer compaction on TPU v6e-1 from ~2.61 ms to ~0.50 ms.
    """
    global _TREE_KV_COMPACT_OP
    if _TREE_KV_COMPACT_OP is not None:
        return _TREE_KV_COMPACT_OP
    import jax
    from torch.tpu import pallas

    def _jax_compact_5d(kv_cache, src_pages, src_offs, dst_pages, dst_offs):
        gathered = kv_cache[src_pages, src_offs]
        return kv_cache.at[dst_pages, dst_offs].set(gathered)

    _jax_compact_5d.__annotations__ = {
        "kv_cache": jax.Array,
        "src_pages": jax.Array,
        "src_offs": jax.Array,
        "dst_pages": jax.Array,
        "dst_offs": jax.Array,
        "return": jax.Array,
    }

    op = pallas.jax_op(
        "pallas::tree_kv_compact_5d",
        _jax_compact_5d,
        donate_argnums=(0,),
    )
    op.register_fake(lambda kv_cache, *args: torch.empty_like(kv_cache))
    _TREE_KV_COMPACT_OP = op
    return op


def _reshape_packed_kv_jax(kv_cache, shape: tuple[int, ...]):
    if kv_cache.shape[-2:] == shape[-2:]:
        return kv_cache.reshape(shape)
    packed = kv_cache.transpose(3, 0, 1, 2, 4)
    packed_shape = (shape[3], *shape[:3], shape[4])
    return packed.reshape(packed_shape).transpose(1, 2, 3, 0, 4)


def _reshape_packed_kv_torch(
    kv_cache: torch.Tensor, shape: tuple[int, ...]
) -> torch.Tensor:
    if kv_cache.shape[-2:] == shape[-2:]:
        return kv_cache.reshape(shape)
    packed = kv_cache.permute(3, 0, 1, 2, 4).contiguous()
    packed_shape = (shape[3], *shape[:3], shape[4])
    return packed.reshape(packed_shape).permute(1, 2, 3, 0, 4).contiguous()


def _get_tree_kv_compact_4d_op(
    pool_shape: tuple[int, ...],
    native_5d_shape: tuple[int, ...],
):
    """Return a donated in-place JAX custom op for 4D shared-pool KV compaction.

    Reinterprets the 4D shared pool ``(num_blocks, block_size, packing, words)``
    as its native 5D paged KV view via the exact same packed-axis transpose used
    by ``_pallas_rpa_kernel_impl``, compacts winning tree slots, and restores
    the 4D pool layout in-place on the donated buffer.
    """
    key = (tuple(pool_shape), tuple(native_5d_shape))
    existing = _TREE_KV_COMPACT_4D_OPS.get(key)
    if existing is not None:
        return existing
    import jax
    from torch.tpu import pallas

    packing = native_5d_shape[3]
    packed_pool_shape = (pool_shape[0], pool_shape[1], 1, packing, pool_shape[3])
    op_idx = len(_TREE_KV_COMPACT_4D_OPS)

    def _jax_compact_4d(kv_cache, src_pages, src_offs, dst_pages, dst_offs):
        kv_5d = _reshape_packed_kv_jax(
            kv_cache.reshape(packed_pool_shape), native_5d_shape
        )
        gathered = kv_5d[src_pages, src_offs]
        new_kv_5d = kv_5d.at[dst_pages, dst_offs].set(gathered)
        return _reshape_packed_kv_jax(new_kv_5d, packed_pool_shape).reshape(pool_shape)

    _jax_compact_4d.__annotations__ = {
        "kv_cache": jax.Array,
        "src_pages": jax.Array,
        "src_offs": jax.Array,
        "dst_pages": jax.Array,
        "dst_offs": jax.Array,
        "return": jax.Array,
    }

    op = pallas.jax_op(
        f"pallas::tree_kv_compact_4d_{op_idx}",
        _jax_compact_4d,
        donate_argnums=(0,),
    )
    op.register_fake(lambda kv_cache, *args: torch.empty_like(kv_cache))
    _TREE_KV_COMPACT_4D_OPS[key] = op
    return op


def compute_4d_pool_compact_spec(
    kv_cache: torch.Tensor,
    num_kv_heads: int,
    head_size: int,
    subpage_split: int = 1,
) -> tuple[tuple[int, ...], int]:
    """Return ``(native_5d_shape, table_scale)`` for a 4D NHD shared KV pool."""
    import math

    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    pool_shape = tuple(kv_cache.shape)
    native_page_shape = PallasAttentionBackend.get_kv_cache_shape(
        1,
        pool_shape[1],
        num_kv_heads,
        head_size,
        kv_cache.dtype,
    )
    native_page_elements = math.prod(native_page_shape[1:])
    pages_per_pool_page = math.prod(pool_shape[1:]) // native_page_elements
    assert pages_per_pool_page % subpage_split == 0, (
        f"4D shared KV pool holds {pages_per_pool_page} native pages, not a "
        f"multiple of subpage_split ({subpage_split})"
    )
    table_scale = pages_per_pool_page // subpage_split
    native_5d_shape = (
        pool_shape[0] * pages_per_pool_page,
        *native_page_shape[1:],
    )
    return native_5d_shape, table_scale


_TREE_KV_COMPACT_INT4_OP = None


def _get_tree_kv_compact_int4_op():
    """Donated in-place JAX custom op for packed INT4 Global KV pages (136, 1, 1, 128)."""
    global _TREE_KV_COMPACT_INT4_OP
    if _TREE_KV_COMPACT_INT4_OP is not None:
        return _TREE_KV_COMPACT_INT4_OP
    import jax
    import jax.numpy as jnp
    from torch.tpu import pallas

    def _jax_compact_int4(kv_cache, src_pages, src_offs, dst_pages, dst_offs):
        gathered_data = kv_cache[src_pages, src_offs]
        out = kv_cache.at[dst_pages, dst_offs].set(gathered_data)
        meta_rows = jnp.arange(128, 136, dtype=jnp.int32)
        sp = src_pages[:, :, None]
        so = src_offs[:, :, None]
        dp = dst_pages[:, :, None]
        do = dst_offs[:, :, None]
        mr = meta_rows[None, None, :]
        gathered_meta = out[sp, mr, 0, 0, so]
        out = out.at[dp, mr, 0, 0, do].set(gathered_meta)
        return out

    _jax_compact_int4.__annotations__ = {
        "kv_cache": jax.Array,
        "src_pages": jax.Array,
        "src_offs": jax.Array,
        "dst_pages": jax.Array,
        "dst_offs": jax.Array,
        "return": jax.Array,
    }

    op = pallas.jax_op(
        "pallas::tree_kv_compact_int4",
        _jax_compact_int4,
        donate_argnums=(0,),
    )
    op.register_fake(lambda kv_cache, *args: torch.empty_like(kv_cache))
    _TREE_KV_COMPACT_INT4_OP = op
    return op


def compact_tree_kv_cache_5d(
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    prefix_lens: torch.Tensor,
    accepted_path_idx: torch.Tensor,
    compact_4d_spec: tuple[tuple[int, ...], int] | None = None,
) -> None:
    """Compact winning Tree-DFlash2 KV entries into contiguous slots
    ``prefix_len .. prefix_len + M - 1`` inside a 5D native or 4D shared-pool
    TPU paged KV cache.
    """
    if kv_cache.ndim not in (4, 5):
        return
    if kv_cache.ndim == 4 and compact_4d_spec is None:
        return
    num_reqs, compact_len = accepted_path_idx.shape
    is_int4_global = (
        kv_cache.ndim == 5
        and kv_cache.dtype == torch.int16
        and int(kv_cache.shape[1]) == 136
    )
    page_size = 128 if is_int4_global else int(kv_cache.shape[1])
    if block_tables.ndim == 1:
        max_blocks = block_tables.shape[0] // max(1, prefix_lens.shape[0])
        bt_2d = block_tables.view(-1, max_blocks)
    else:
        bt_2d = block_tables
    max_col = bt_2d.shape[1] - 1

    req_rows = torch.arange(num_reqs, device=kv_cache.device, dtype=torch.long)[:, None]
    offsets = torch.arange(compact_len, device=kv_cache.device, dtype=torch.long)[None, :]
    p_lens = prefix_lens[:num_reqs].to(torch.long)[:, None]

    src_pos = p_lens + accepted_path_idx.to(torch.long)
    dst_pos = p_lens + offsets

    src_pages = bt_2d[req_rows, (src_pos // page_size).clamp(max=max_col)].to(torch.long)
    src_offs = src_pos % page_size
    dst_pages = bt_2d[req_rows, (dst_pos // page_size).clamp(max=max_col)].to(torch.long)
    dst_offs = dst_pos % page_size

    if kv_cache.ndim == 4:
        assert compact_4d_spec is not None
        native_5d_shape, table_scale = compact_4d_spec
        if table_scale > 1:
            src_pages = src_pages * table_scale
            dst_pages = dst_pages * table_scale
        if kv_cache.device.type == "tpu":
            op = _get_tree_kv_compact_4d_op(tuple(kv_cache.shape), native_5d_shape)
            new_kv = op(
                kv_cache,
                src_pages.to(torch.int32),
                src_offs.to(torch.int32),
                dst_pages.to(torch.int32),
                dst_offs.to(torch.int32),
            )
            kv_cache.copy_(new_kv)
            return
        pool_shape = tuple(kv_cache.shape)
        packing = native_5d_shape[3]
        packed_pool_shape = (pool_shape[0], pool_shape[1], 1, packing, pool_shape[3])
        kv_5d = _reshape_packed_kv_torch(
            kv_cache.reshape(packed_pool_shape), native_5d_shape
        )
        gathered = kv_5d[src_pages, src_offs].clone()
        kv_5d[dst_pages, dst_offs] = gathered
        restored = _reshape_packed_kv_torch(kv_5d, packed_pool_shape).reshape(pool_shape)
        kv_cache.copy_(restored)
        return

    if kv_cache.device.type == "tpu":
        op = _get_tree_kv_compact_int4_op() if is_int4_global else _get_tree_kv_compact_op()
        new_kv = op(
            kv_cache,
            src_pages.to(torch.int32),
            src_offs.to(torch.int32),
            dst_pages.to(torch.int32),
            dst_offs.to(torch.int32),
        )
        kv_cache.copy_(new_kv)
        return

    # Read all winning rows before writing back (safe under arbitrary permutations).
    gathered = kv_cache[src_pages, src_offs].clone()
    kv_cache[dst_pages, dst_offs] = gathered
    if is_int4_global:
        meta_rows = torch.arange(128, 136, device=kv_cache.device, dtype=torch.long)
        sp = src_pages[:, :, None]
        so = src_offs[:, :, None]
        dp = dst_pages[:, :, None]
        do = dst_offs[:, :, None]
        mr = meta_rows[None, None, :]
        gathered_meta = kv_cache[sp, mr, 0, 0, so].clone()
        kv_cache[dp, mr, 0, 0, do] = gathered_meta


def compact_tree_aux_hidden(
    aux_hidden_states: list[torch.Tensor],
    accepted_path_idx: torch.Tensor,
    tree_size: int | None = None,
) -> list[torch.Tensor]:
    """Reorder the first ``R * M`` rows of each target aux hidden state tensor
    along ``accepted_path_idx [R, M]`` so DFlash2 context-KV updates write
    only the winning root-to-leaf path in contiguous order.
    """
    if not aux_hidden_states:
        return aux_hidden_states
    num_reqs, compact_len = accepted_path_idx.shape
    stride = tree_size if tree_size is not None else compact_len
    n_tree_tokens = num_reqs * stride
    base = (
        torch.arange(num_reqs, device=accepted_path_idx.device, dtype=torch.long)[:, None]
        * stride
    )
    src_idx = (base + accepted_path_idx.to(torch.long)).reshape(-1)
    dst_idx = (
        base
        + torch.arange(compact_len, device=accepted_path_idx.device, dtype=torch.long)[None, :]
    ).reshape(-1)
    compacted: list[torch.Tensor] = []
    for h in aux_hidden_states:
        if h.shape[0] < n_tree_tokens:
            compacted.append(h)
            continue
        out = h.clone()
        out[dst_idx] = h[src_idx]
        compacted.append(out)
    return compacted
