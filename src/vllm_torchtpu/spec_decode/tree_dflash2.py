# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vllm-tpu contributors
"""Tree-DFlash2 (Diffusion Draft Tree) builder, local tree attention, and
exact greedy tree verifier for Google TPU.

DFlash2 produces per-step top-K candidates ``candidate_ids [R, N, K]`` and
Markov transition edge scores ``edges [R, N, K, K]`` in a single parallel
drafter forward pass (~1.1 ms on TPU v6e-1).

Instead of walking only a single linear chain (length N <= 15), Tree-DFlash2
expands a high-probability candidate tree of ``tree_size`` nodes (including the
root anchor at slot 0) directly from ``edges`` via best-first search:

  - Node 0: root anchor token (depth 0, parent -1)
  - Nodes 1..tree_size-1: top-probability multi-branch continuations

Because TPU v6e-1 has 1,836 TOPS INT8 and 1,600 GB/s HBM (ridge point ~1,150
ops/byte), verifying a 32-node or 48-node tree at low concurrency costs almost
the exact same ~10-11 ms/step as verifying 16 linear tokens while raising
prose acceptance length substantially.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm_torchtpu.layers.adapter.cp_attention import merge_attn_results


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
    attn_mask: torch.Tensor
    # [R, N] best linear chain extracted from the tree (fallback / adaptive conf).
    linear_draft_ids: torch.Tensor | None = None
    # [R, N] per-step marginal survival confidence for adaptive verification.
    linear_confidences: torch.Tensor | None = None

    @property
    def ancestor_mask(self) -> torch.Tensor:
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
    adj[batch_idx, row_idx, safe_parent] = adj[batch_idx, row_idx, safe_parent] | has_parent

    # Transitive closure via 4 boolean matmul squarings (2^4 = 16 > max_depth=15).
    reach = adj.to(torch.float32)
    for _ in range(4):
        reach = (torch.bmm(reach, reach) > 0).to(torch.float32)
    return reach > 0


def build_dflash2_tree(
    edges: torch.Tensor,
    candidate_ids: torch.Tensor,
    anchor_ids: torch.Tensor,
    tree_size: int = 32,
    branch_schedule: tuple[int, ...] | None = None,
) -> DraftTreeBatch:
    """Build a TPU-traceable high-probability draft tree from DFlash2 edges.

    Args:
        edges: FP32 ``[R, N, K, K]`` transition scores from CandidateSelector.
        candidate_ids: ``[R, N, K]`` candidate token IDs per draft step.
        anchor_ids: ``[R]`` root anchor token IDs.
        tree_size: Total tree nodes including root anchor (default 32).
        branch_schedule: Optional explicit per-depth node budget summing to
            ``tree_size - 1``. If None, automatically allocates extra branching
            at shallow depths (where prose uncertainty is highest) while
            retaining full depth-N lookahead for code/counting.

    Returns:
        DraftTreeBatch with static shapes suitable for ``torch.compile(backend="tpu")``.
    """
    num_reqs, num_steps, top_k = candidate_ids.shape
    device = candidate_ids.device
    log_probs = F.log_softmax(edges.float(), dim=-1)  # [R, N, K, K]

    # Also compute the greedy linear chain + per-step confidences (for adaptive
    # verification and linear fallback).
    probs = torch.exp(log_probs)
    prev = torch.zeros(num_reqs, 1, 1, dtype=torch.long, device=device)
    lin_tokens = []
    lin_confs = []
    for s in range(num_steps):
        row_lp = log_probs[:, s].gather(1, prev.expand(-1, 1, top_k)).squeeze(1)
        row_p = probs[:, s].gather(1, prev.expand(-1, 1, top_k)).squeeze(1)
        idx = row_lp.argmax(dim=-1, keepdim=True)
        lin_tokens.append(candidate_ids[:, s].gather(1, idx))
        lin_confs.append(row_p.gather(1, idx))
        prev = idx[:, :, None]
    linear_draft_ids = torch.cat(lin_tokens, dim=1)  # [R, N]
    linear_confidences = torch.cat(lin_confs, dim=1)  # [R, N]

    if branch_schedule is None:
        budget = max(1, tree_size - 1)
        if budget <= num_steps and budget >= 8:
            # Fixed-window Tree-DFlash2 (e.g. T=16, budget=15 inside a K=15 slot):
            # Reallocate low-acceptance tail positions (pos 8..14 have <1% accept
            # on prose) into shallow multi-branch beams so the tree genuinely
            # branches where prose uncertainty is highest!
            base_depth = min(num_steps, max(5, budget // 2 + 1))
            sched = [1] * base_depth
            remaining = budget - base_depth
        else:
            # Expanded tree (e.g. T=24..48 > num_steps): keep full depth-N chain
            # for code/counting and spend all extra budget branching shallow depths.
            sched = [1] * min(num_steps, budget)
            remaining = max(0, budget - len(sched))
        # Weight shallow depths heavily (depth 0, 1, 2, 3, 4, 5)
        shallow_weights = [4, 4, 3, 3, 2, 2, 1, 1]
        idx_w = 0
        while remaining > 0 and len(sched) > 0:
            d = idx_w % min(len(sched), len(shallow_weights))
            cap = min(top_k, shallow_weights[d] + 1)
            if sched[d] < cap:
                sched[d] += 1
                remaining -= 1
            else:
                # Spread any leftover across remaining depths
                placed = False
                for dd in range(len(sched)):
                    if sched[dd] < top_k:
                        sched[dd] += 1
                        remaining -= 1
                        placed = True
                        break
                if not placed:
                    break
            idx_w += 1
        branch_schedule = tuple(sched)

    # Beam-expand level by level: at each depth s, expand all active parent
    # beams (prev_b beams x top_k children) and pick the top `width_s` nodes
    # by cumulative path log-probability! Pure static-shape XLA ops!
    token_chunks = [anchor_ids.to(candidate_ids.dtype).unsqueeze(1)]  # [R, 1]
    parent_chunks = [torch.full((num_reqs, 1), -1, dtype=torch.long, device=device)]
    depth_chunks = [torch.zeros((num_reqs, 1), dtype=torch.long, device=device)]

    prev_scores = torch.zeros((num_reqs, 1), dtype=torch.float32, device=device)
    prev_cand_idx = torch.zeros((num_reqs, 1), dtype=torch.long, device=device)
    prev_node_offset = 0
    prev_width = 1
    next_offset = 1

    for s, width_s in enumerate(branch_schedule):
        if width_s <= 0 or s >= num_steps:
            break
        # Gather transition log-probs for each active parent beam:
        # log_probs[:, s]: [R, K, K], prev_cand_idx: [R, prev_width]
        gather_idx = prev_cand_idx.unsqueeze(-1).expand(-1, -1, top_k)
        trans_lp = log_probs[:, s].gather(1, gather_idx)  # [R, prev_width, K]
        cand_scores = prev_scores.unsqueeze(-1) + trans_lp  # [R, prev_width, K]
        flat_scores = cand_scores.reshape(num_reqs, prev_width * top_k)

        k_pick = min(width_s, prev_width * top_k)
        top_scores, top_flat_idx = torch.topk(flat_scores, k=k_pick, dim=-1)
        chosen_beam = top_flat_idx // top_k  # [R, k_pick]
        chosen_cand = top_flat_idx % top_k  # [R, k_pick]

        chosen_tokens = candidate_ids[:, s].gather(1, chosen_cand)
        chosen_parents = prev_node_offset + chosen_beam
        chosen_depths = torch.full(
            (num_reqs, k_pick), s + 1, dtype=torch.long, device=device
        )

        token_chunks.append(chosen_tokens)
        parent_chunks.append(chosen_parents)
        depth_chunks.append(chosen_depths)

        prev_scores = top_scores
        prev_cand_idx = chosen_cand
        prev_node_offset = next_offset
        prev_width = k_pick
        next_offset += k_pick

    token_ids = torch.cat(token_chunks, dim=1)
    parent_idx = torch.cat(parent_chunks, dim=1)
    depth = torch.cat(depth_chunks, dim=1)
    attn_mask = build_tree_ancestor_mask(parent_idx)

    return DraftTreeBatch(
        token_ids=token_ids,
        parent_idx=parent_idx,
        depth=depth,
        attn_mask=attn_mask,
        linear_draft_ids=linear_draft_ids,
        linear_confidences=linear_confidences,
    )


def tree_masked_local_attention(
    q: torch.Tensor,  # [R, M, H_q, D]
    k: torch.Tensor,  # [R, M, H_kv, D]
    v: torch.Tensor,  # [R, M, H_kv, D]
    tree_mask: torch.Tensor,  # [R, M, M] bool
    sm_scale: float,
    soft_cap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact masked local self-attention over the M tree nodes.

    Returns:
        out_tree: [R, M, H_q, D] (float32)
        lse_tree: [R, M, H_q]    (float32 natural log-sum-exp)
    """
    r, m, h_q, d = q.shape
    h_kv = k.shape[2]
    gqa = h_q // h_kv

    # Expand KV heads to match Q heads (GQA 16:1 on Muse Glimmer 1.5).
    k_exp = k.unsqueeze(3).expand(r, m, h_kv, gqa, d).reshape(r, m, h_q, d)
    v_exp = v.unsqueeze(3).expand(r, m, h_kv, gqa, d).reshape(r, m, h_q, d)

    # [R, H_q, M, D]
    qt = q.transpose(1, 2).float()
    kt = k_exp.transpose(1, 2).float()
    vt = v_exp.transpose(1, 2).float()

    scores = torch.matmul(qt, kt.transpose(-1, -2)) * sm_scale  # [R, H_q, M, M]
    if soft_cap is not None and soft_cap > 0.0:
        scores = torch.tanh(scores / soft_cap) * soft_cap
    mask_4d = tree_mask.unsqueeze(1)  # [R, 1, M, M]
    scores = scores.masked_fill(~mask_4d, float("-inf"))

    lse = torch.logsumexp(scores, dim=-1)  # [R, H_q, M]
    weights = torch.exp(scores - lse.unsqueeze(-1))
    weights = torch.where(mask_4d, weights, torch.zeros_like(weights))
    out = torch.matmul(weights, vt)  # [R, H_q, M, D]

    return out.transpose(1, 2), lse.transpose(1, 2)


def merge_prefix_and_tree_attention(
    out_prefix: torch.Tensor,  # [R*M, H_q, D]
    lse_prefix: torch.Tensor,  # [R*M, H_q]
    q_tree: torch.Tensor,  # [R, M, H_q, D]
    k_tree: torch.Tensor,  # [R, M, H_kv, D]
    v_tree: torch.Tensor,  # [R, M, H_kv, D]
    tree_mask: torch.Tensor,  # [R, M, M]
    sm_scale: float,
    soft_cap: float | None = None,
) -> torch.Tensor:
    """Combine cached-prefix RPA output with exact tree-masked local attention."""
    r, m, h_q, d = q_tree.shape
    out_tree, lse_tree = tree_masked_local_attention(
        q_tree, k_tree, v_tree, tree_mask, sm_scale, soft_cap=soft_cap
    )
    combined_out, _ = merge_attn_results(
        out_prefix.float(),
        lse_prefix.float(),
        out_tree.reshape(r * m, h_q, d),
        lse_tree.reshape(r * m, h_q),
    )
    return combined_out.to(q_tree.dtype)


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tensor-returning wrapper around ``verify_dflash2_tree_greedy``.

    Returns:
        accepted_tokens: ``[R, M]`` int32 padded with ``invalid_token_id``
        num_accepted: ``[R]`` int32 accepted token counts (1..M)
        accepted_path_idx: ``[R, M]`` int32 winning tree node indices (0-padded)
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
    for r, (toks, nodes) in enumerate(zip(all_tokens, all_nodes, strict=True)):
        n_t = min(len(toks), tree_size)
        n_p = min(len(nodes), tree_size)
        tok_out[r, :n_t] = torch.tensor(toks[:n_t], dtype=torch.int32)
        cnt_out[r] = n_t
        path_out[r, :n_p] = torch.tensor(nodes[:n_p], dtype=torch.int32)
    return tok_out.to(device), cnt_out.to(device), path_out.to(device)


def compact_tree_kv_cache_5d(
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    prefix_lens: torch.Tensor,
    accepted_path_idx: torch.Tensor,
) -> None:
    """Compact winning Tree-DFlash2 KV entries into contiguous slots
    ``prefix_len .. prefix_len + T - 1`` inside a 5D TPU RPA v3 KV cache.
    """
    if kv_cache.ndim != 5:
        return
    num_reqs, tree_size = accepted_path_idx.shape
    page_size = int(kv_cache.shape[1])
    if block_tables.ndim == 1:
        max_blocks = block_tables.shape[0] // max(1, prefix_lens.shape[0])
        bt_2d = block_tables.view(-1, max_blocks)
    else:
        bt_2d = block_tables

    req_rows = torch.arange(num_reqs, device=kv_cache.device, dtype=torch.long)[:, None]
    offsets = torch.arange(tree_size, device=kv_cache.device, dtype=torch.long)[None, :]
    p_lens = prefix_lens[:num_reqs].to(torch.long)[:, None]

    src_pos = p_lens + accepted_path_idx.to(torch.long)
    dst_pos = p_lens + offsets

    src_pages = bt_2d[req_rows, src_pos // page_size].to(torch.long)
    src_offs = src_pos % page_size
    dst_pages = bt_2d[req_rows, dst_pos // page_size].to(torch.long)
    dst_offs = dst_pos % page_size

    # Read all winning rows before writing back (safe under arbitrary permutations).
    gathered = kv_cache[src_pages, src_offs].clone()
    kv_cache[dst_pages, dst_offs] = gathered


def compact_tree_aux_hidden(
    aux_hidden_states: list[torch.Tensor],
    accepted_path_idx: torch.Tensor,
) -> list[torch.Tensor]:
    """Reorder the first ``R * T`` rows of each target aux hidden state tensor
    along ``accepted_path_idx [R, T]`` so DFlash2 context-KV updates write
    only the winning root-to-leaf path in contiguous order.
    """
    if not aux_hidden_states:
        return aux_hidden_states
    num_reqs, tree_size = accepted_path_idx.shape
    n_tree_tokens = num_reqs * tree_size
    base = (
        torch.arange(num_reqs, device=accepted_path_idx.device, dtype=torch.long)[:, None]
        * tree_size
    )
    flat_idx = (base + accepted_path_idx.to(torch.long)).reshape(-1)
    compacted: list[torch.Tensor] = []
    for h in aux_hidden_states:
        if h.shape[0] < n_tree_tokens:
            compacted.append(h)
            continue
        out = h.clone()
        out[:n_tree_tokens] = h[flat_idx]
        compacted.append(out)
    return compacted
