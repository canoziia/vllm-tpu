# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Model-agnostic greedy DFlash2 proposer for TPU with runtime Tree-DFlash2
and adaptive-verification confidence support.

Follows upstream's ``DFlash2Speculator`` draft step
(``vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py``):
run the drafter backbone, compute top-k candidates per mask slot, score
transition edges with the candidate selector, and walk either:
  - linear greedy chain (default, zero extra overhead), or
  - beam-expanded Tree-DFlash2 draft tree when toggled at runtime via
    ``vllm_xargs={"tree_dflash2": True, "tree_size": 16..64}`` or env
    ``VLLM_TPU_TREE_DFLASH2=1``.

Everything else (context K/V, input layout, buckets, precompile, DP lockstep,
async) is inherited from ``DFlashProposer``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.config import VllmConfig

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DraftConfidences
from vllm_torchtpu.spec_decode.dflash2_layers import (
    CandidateSelector as TpuCandidateSelector,
)
from vllm_torchtpu.spec_decode.dflash2_layers import (
    DFlashGroupedConv as TpuDFlashGroupedConv,
)
from vllm_torchtpu.spec_decode.tree_dflash2 import (
    DraftTreeBatch,
    build_dflash2_tree,
    verify_dflash2_tree_greedy_tensors,
)

logger = init_logger(__name__)


def selector_walk(
    edges: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> torch.Tensor:
    """Greedy sequential walk over selector edges, one candidate per step.

    Follows upstream's ``_selector_walk_kernel``. Step 0 reads predecessor
    row 0 (every row holds the anchor score); step ``s > 0`` reads the row of
    the candidate chosen at ``s - 1``.

    Args:
        edges: FP32 ``[R, N, top_k, top_k]`` transition scores.
        candidate_ids: ``[R, N, top_k]`` candidate token IDs.

    Returns:
        Draft token IDs ``[R, N]`` in ``candidate_ids.dtype``.
    """
    draft_ids, _ = selector_walk_with_confidence(edges, candidate_ids)
    return draft_ids


def selector_walk_with_confidence(
    edges: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy walk returning both ``draft_ids [R, N]`` and per-step softmax
    confidence ``conf [R, N]`` in ``(0, 1]`` for AdaptiveVerificationManager.
    """
    num_reqs, num_steps, top_k = candidate_ids.shape
    assert edges.shape == (num_reqs, num_steps, top_k, top_k), edges.shape
    edges_f32 = edges.float()
    previous = torch.zeros(num_reqs, 1, 1, dtype=torch.long, device=edges.device)
    tokens = []
    confs = []
    for step in range(num_steps):
        row = edges_f32[:, step].gather(1, previous.expand(-1, 1, top_k)).squeeze(1)
        probs = torch.softmax(row, dim=-1)
        conf, index = probs.max(dim=-1, keepdim=True)
        tokens.append(candidate_ids[:, step].gather(1, index))
        confs.append(conf)
        previous = index[:, :, None]
    return torch.cat(tokens, dim=1), torch.cat(confs, dim=1)


def _upgrade_dflash2_layers_for_tpu(
    draft_model: torch.nn.Module, draft_block_size: int | None = None
) -> None:
    """Replace upstream @support_torch_compile CandidateSelector and
    DFlashGroupedConv with TPU's @ignore_torch_compile / FP32-exact subclasses
    (zero-copy parameter sharing) so DFlash2Proposer._dflash_forward_and_sample
    compiles as one single XLA graph without nested torch.compile breaks.
    """
    inner = getattr(draft_model, "model", None)
    if inner is None:
        return
    selector = getattr(inner, "candidate_selector", None)
    if selector is not None and not isinstance(selector, TpuCandidateSelector):
        selector.__class__ = TpuCandidateSelector
        logger.info("Upgraded DFlash2 CandidateSelector to TPU @ignore_torch_compile impl.")

    upgraded_convs = 0
    for layer in getattr(inner, "layers", ()):
        for attr in ("attention_conv", "mlp_conv"):
            conv = getattr(layer, attr, None)
            if conv is not None:
                if not isinstance(conv, TpuDFlashGroupedConv):
                    conv.__class__ = TpuDFlashGroupedConv
                    upgraded_convs += 1
                if draft_block_size is not None and getattr(conv, "block_size", None) != draft_block_size:
                    conv.block_size = draft_block_size
    if upgraded_convs:
        logger.info(
            "Upgraded %d DFlash2 DFlashGroupedConv modules to TPU FP32-exact impl (block_size=%s).",
            upgraded_convs,
            draft_block_size,
        )


class DFlash2Proposer(DFlashProposer):
    """``DFlashProposer`` whose draft step ends in the candidate selector."""

    def __init__(self, runner, vllm_config: VllmConfig) -> None:
        super().__init__(runner, vllm_config)
        spec = self.speculative_config
        if spec.draft_sample_method != "greedy":
            # TODO(#3602): support probabilistic DFlash2 drafting.
            raise NotImplementedError(
                "DFlash2 on TPU only supports greedy drafting "
                f"(draft_sample_method='greedy'), got {spec.draft_sample_method!r}; "
                "set draft_sample_method='greedy'."
            )
        self._default_tree_enabled = os.environ.get("VLLM_TPU_TREE_DFLASH2", "0") == "1"
        # Native drafter block_size (16 for Muse Glimmer DFlash2: 1 anchor + 15
        # mask slots) is decoupled from num_speculative_tokens (up to 31 when
        # T=32 Tree-DFlash2 is enabled) so the 5L drafter always runs at its
        # trained block_size while tree expansion can emit up to 32 nodes.
        native_blk = self.dflash_config.get("block_size")
        if native_blk is None:
            hf_cfg = spec.draft_model_config.hf_config
            native_blk = getattr(hf_cfg, "block_size", None)
        sched_window = self._query_block_size(spec.num_speculative_tokens)
        if native_blk is not None:
            self._draft_block_size = min(int(native_blk), sched_window)
        else:
            # Standard DFlash2 checkpoints train with block_size=16 (K=15).
            self._draft_block_size = min(16, sched_window) if sched_window > 16 else sched_window
        max_tree_cap = min(32, sched_window)
        self._default_tree_size = min(
            max_tree_cap,
            int(os.environ.get("VLLM_TPU_TREE_SIZE", str(max_tree_cap))),
        )
        self._step_tree_enabled: bool = self._default_tree_enabled
        self._step_tree_size: int = self._default_tree_size
        self._step_override_max_block: int | None = None
        self.use_confidence_head: bool = bool(spec.enable_adaptive_verification)
        self._draft_confidences: DraftConfidences | None = None
        self._last_draft_trees: list[DraftTreeBatch] | None = None
        # Per-request pending Tree-DFlash2 topology for the next target verify
        # step: req_id -> (parent_idx [T], depth [T], ancestor_bits [T]).
        self._pending_trees_by_req: dict[
            str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._step_tree_req_ids: set[str] = set()

    @property
    def block_size(self) -> int:
        """Native query block size for the DFlash2 drafter backbone."""
        return self._draft_block_size

    def _step_block_size(self, num_reqs: int) -> int:
        blk = super()._step_block_size(num_reqs)
        if self._step_override_max_block is not None:
            blk = min(blk, self._step_override_max_block)
        return blk

    def configure_step_controls(
        self,
        spec_control_overrides: dict[str, dict[str, Any]] | None,
        num_scheduled_reqs: int | None = None,
    ) -> None:
        """Apply per-step runtime controls from SchedulerOutput (spec_k, tree_dflash2, tree_size)."""
        max_tree_cap = min(32, 1 + self.speculative_config.num_speculative_tokens)
        self._step_override_max_block = None
        if not spec_control_overrides:
            self._step_tree_enabled = self._default_tree_enabled
            self._step_tree_size = max(2, min(max_tree_cap, self._default_tree_size))
            self._step_tree_req_ids = set()
            return
        if (
            self._spec_token_budget() > 0
            and num_scheduled_reqs is not None
            and num_scheduled_reqs > 0
            and len(spec_control_overrides) >= num_scheduled_reqs
        ):
            ks = [ctrl.get("spec_k") for ctrl in spec_control_overrides.values()]
            if all(k is not None for k in ks):
                max_k = max(int(k) for k in ks if k is not None)
                if max_k > 0:
                    need_blk = max_k + 1
                    pow2 = 2
                    while pow2 < need_blk and pow2 < self.block_size:
                        pow2 *= 2
                    if pow2 < self.block_size:
                        self._step_override_max_block = pow2
        tree_req_ids = {
            req_id
            for req_id, ctrl in spec_control_overrides.items()
            if bool(
                self._default_tree_enabled
                if ctrl.get("tree_dflash2") is None
                else ctrl.get("tree_dflash2")
            )
        }
        any_tree = bool(tree_req_ids)
        max_tree_size = max(
            (
                int(
                    self._default_tree_size
                    if ctrl.get("tree_size") is None
                    else ctrl.get("tree_size")
                )
                for ctrl in spec_control_overrides.values()
            ),
            default=self._default_tree_size,
        )
        self._step_tree_enabled = any_tree
        # Cap active tree_size to min(32, 1 + K_max) for uint32 bitmask RPA.
        self._step_tree_size = max(2, min(max_tree_cap, max_tree_size))
        self._step_tree_req_ids = tree_req_ids

    def pop_active_tree_for_chunk(
        self,
        req_ids: list[str],
        query_lens: list[int],
        input_ids: torch.Tensor,
    ) -> DraftTreeBatch | None:
        """Consume pending Tree-DFlash2 topologies if every request in the chunk
        has a matching full-window pending tree; otherwise clear stale entries
        and return None (falling back to standard linear verification).
        """
        if not self._pending_trees_by_req or not req_ids:
            return None
        entries = [self._pending_trees_by_req.pop(rid, None) for rid in req_ids]
        if any(e is None for e in entries):
            return None
        tree_size = int(entries[0][0].shape[0])
        if any(
            int(e[0].shape[0]) != tree_size or int(ql) != tree_size
            for e, ql in zip(entries, query_lens, strict=True)
        ):
            return None
        num_reqs = len(req_ids)
        n_tokens = num_reqs * tree_size
        if input_ids.shape[0] < n_tokens:
            return None
        token_ids = input_ids[:n_tokens].view(num_reqs, tree_size)
        parent_idx = torch.stack([e[0] for e in entries], dim=0)
        depth = torch.stack([e[1] for e in entries], dim=0)
        ancestor_bits = torch.stack([e[2] for e in entries], dim=0)
        return DraftTreeBatch(
            token_ids=token_ids,
            parent_idx=parent_idx,
            depth=depth,
            ancestor_bits=ancestor_bits,
        )

    def take_draft_confidences(self) -> DraftConfidences | None:
        """Consume the latest per-chunk draft confidences ``DraftConfidences``."""
        confs, self._draft_confidences = self._draft_confidences, None
        return confs

    def take_draft_trees(self) -> list[DraftTreeBatch] | None:
        """Consume the latest per-chunk Tree-DFlash2 draft trees."""
        trees = self._last_draft_trees
        self._last_draft_trees = None
        return trees

    def _observe_draft_aux(
        self, aux: torch.Tensor, chunk_index: int, chunk
    ) -> None:
        if not self.use_confidence_head:
            return
        if chunk_index == 0:
            self._draft_confidences = DraftConfidences([], [])
        assert self._draft_confidences is not None
        self._draft_confidences.chunks.append(aux)
        self._draft_confidences.spans.append((chunk.start_index, chunk.num_reqs))

    def load_model(self, target_model) -> None:
        super().load_model(target_model)
        assert self.draft_model is not None
        _upgrade_dflash2_layers_for_tpu(
            self.draft_model, draft_block_size=self.block_size
        )
        for attr in ("compute_candidates", "candidate_head_hbm_bytes"):
            if not hasattr(self.draft_model, attr):
                raise RuntimeError(
                    f"DFlash2 draft model lacks {attr}(); expected a "
                    "DFlash2-family drafter."
                )
        if not (
            hasattr(self.draft_model, "model")
            and hasattr(self.draft_model.model, "candidate_selector")
            and hasattr(self.draft_model.model.candidate_selector, "top_k")
        ):
            raise RuntimeError(
                "DFlash2 draft model lacks model.candidate_selector.top_k; "
                "expected a DFlash2-family drafter."
            )

    def draft_step_hbm_bytes(self) -> int:
        """Peak transient HBM of one draft step at the largest draft bucket.

        ``profile_run`` runs only a target forward, so the KV-cache budget must
        leave this free before draft warmup runs. The drafter's
        ``candidate_head_hbm_bytes(drafts, head_bytes)`` must cover the
        candidate-head logits plus any top-k sort workspace.
        """
        assert self.draft_model is not None
        tokens = max(self.draft_forward_buckets())
        drafts = (tokens // self.block_size) * (self.block_size - 1)
        selector = self.draft_model.model.candidate_selector
        top_k = int(selector.top_k)
        rank = int(selector.predecessor_codebook.shape[1])
        draft_tp = (
            1
            if self._draft_replicated
            else self.vllm_config.parallel_config.tensor_parallel_size
        )
        intermediate = (
            self.speculative_config.draft_model_config.hf_config.intermediate_size
            // draft_tp
        )
        model_config = self.vllm_config.model_config
        act_bytes = (
            model_config.dtype.itemsize
            if isinstance(model_config.dtype, torch.dtype)
            else torch.bfloat16.itemsize
        )
        head_dtype = model_config.head_dtype
        head_bytes = (
            head_dtype.itemsize if isinstance(head_dtype, torch.dtype) else act_bytes
        )
        candidate_head_bytes = self.draft_model.candidate_head_hbm_bytes(
            drafts, head_bytes
        )
        fp32_bytes = torch.float32.itemsize
        return (
            candidate_head_bytes  # candidate-head logits and top-k workspace
            + tokens * 2 * intermediate * act_bytes  # MLP gate_up activations
            + drafts * top_k * top_k * fp32_bytes  # FP32 selector edge scores
            + 2 * drafts * top_k * rank * fp32_bytes  # FP32 codebook gathers
        )

    @tpu_compile
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.draft_model is not None
        hidden = self.draft_model.model(input_ids=input_ids, positions=positions)
        padded_num_reqs = hidden.shape[0] // block_size
        num_block_tokens = padded_num_reqs * block_size
        blocks = hidden[:num_block_tokens].view(padded_num_reqs, block_size, -1)
        # Mask slots (block offsets 1..N) predict drafts; slot 0 is the anchor.
        mask_hidden = blocks[:, 1:]
        candidate_ids, unary_logits = self.draft_model.compute_candidates(
            mask_hidden.flatten(0, 1)
        )
        candidate_ids = candidate_ids.view(padded_num_reqs, block_size - 1, -1)
        unary_logits = unary_logits.view_as(candidate_ids)
        anchor_ids = input_ids[:num_block_tokens].view(padded_num_reqs, block_size)[
            :, 0
        ]
        edges = self.draft_model.model.candidate_selector(
            candidate_ids, unary_logits, mask_hidden, anchor_ids
        )
        draft_ids, confidences = selector_walk_with_confidence(edges, candidate_ids)
        return draft_ids, confidences

    @tpu_compile
    def _dflash_forward_tree(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        tree_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compiled XLA graph for Tree-DFlash2 drafting.

        Returns:
            ``(tree_token_ids [R, T], parent_idx [R, T], depth [R, T],
            ancestor_mask [R, T, T], linear_conf [R, N])``.
        """
        assert self.draft_model is not None
        hidden = self.draft_model.model(input_ids=input_ids, positions=positions)
        padded_num_reqs = hidden.shape[0] // block_size
        num_block_tokens = padded_num_reqs * block_size
        blocks = hidden[:num_block_tokens].view(padded_num_reqs, block_size, -1)
        mask_hidden = blocks[:, 1:]
        candidate_ids, unary_logits = self.draft_model.compute_candidates(
            mask_hidden.flatten(0, 1)
        )
        candidate_ids = candidate_ids.view(padded_num_reqs, block_size - 1, -1)
        unary_logits = unary_logits.view_as(candidate_ids)
        anchor_ids = input_ids[:num_block_tokens].view(padded_num_reqs, block_size)[
            :, 0
        ]
        edges = self.draft_model.model.candidate_selector(
            candidate_ids, unary_logits, mask_hidden, anchor_ids
        )
        tree = build_dflash2_tree(
            edges=edges,
            candidate_ids=candidate_ids,
            anchor_ids=anchor_ids,
            tree_size=tree_size,
        )
        assert tree.linear_confidences is not None
        return (
            tree.token_ids,
            tree.parent_idx,
            tree.depth,
            tree.ancestor_bits,
            tree.linear_confidences,
        )

    def _set_draft_conv_block_size(self, block_size: int) -> None:
        inner = getattr(self.draft_model, "model", None)
        if inner is None:
            return
        for layer in getattr(inner, "layers", ()):
            for attr in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, attr, None)
                if conv is not None and getattr(conv, "block_size", None) != block_size:
                    conv.block_size = block_size

    def _draft_forward(
        self,
        forward_context,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        chunk,
        warmup: bool = False,
        block_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch to compiled linear DFlash2 or Tree-DFlash2 draft graph."""
        blk = self.block_size if block_size is None else block_size
        target_k = self.speculative_config.num_speculative_tokens
        budget = self._spec_token_budget()
        allow_tree = (
            not warmup
            and self._step_tree_enabled
            and blk == self.block_size
            and (
                budget <= 0
                or chunk is None
                or chunk.num_reqs * self._step_tree_size <= budget
            )
        )
        self._set_draft_conv_block_size(blk)
        if allow_tree:
            with forward_context():
                tree_tokens, parent_idx, depth, ancestor_bits, confs = (
                    self._dflash_forward_tree(
                        input_ids, positions, blk, self._step_tree_size
                    )
                )
            tree = DraftTreeBatch(
                token_ids=tree_tokens,
                parent_idx=parent_idx,
                depth=depth,
                ancestor_bits=ancestor_bits,
            )
            if self._last_draft_trees is None:
                self._last_draft_trees = []
            self._last_draft_trees.append(tree)
            if chunk is not None:
                req_ids = self.runner.input_batch.req_ids[
                    chunk.start_index : chunk.start_index + chunk.num_reqs
                ]
                for row_idx, rid in enumerate(req_ids):
                    if (
                        self._default_tree_enabled
                        or rid in self._step_tree_req_ids
                    ):
                        self._pending_trees_by_req[rid] = (
                            parent_idx[row_idx],
                            depth[row_idx],
                            ancestor_bits[row_idx],
                        )
                    else:
                        self._pending_trees_by_req.pop(rid, None)
            k_tree = self._step_tree_size - 1
            out_tokens = tree_tokens[:, 1 : 1 + k_tree]
            if k_tree < target_k:
                out_tokens = torch.nn.functional.pad(
                    out_tokens, (0, target_k - k_tree), value=0
                )
            return out_tokens, confs

        self._last_draft_trees = None
        lin_tokens, confs = super()._draft_forward(
            forward_context,
            input_ids,
            positions,
            chunk,
            warmup=warmup,
            block_size=blk,
        )
        if lin_tokens.shape[1] < target_k:
            lin_tokens = torch.nn.functional.pad(
                lin_tokens, (0, target_k - lin_tokens.shape[1]), value=0
            )
        return lin_tokens, confs

    @staticmethod
    def verify_tree_greedy(
        tree: DraftTreeBatch,
        target_argmax: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact greedy tree verification on TPU."""
        return verify_dflash2_tree_greedy_tensors(tree, target_argmax)
