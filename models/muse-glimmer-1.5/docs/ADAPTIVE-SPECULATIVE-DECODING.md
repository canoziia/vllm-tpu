# Dynamic `spec_k`, DFlash2 & Tree-DFlash2 on TPU v6e-1

## 1. Zero-Restart Per-Request Controls (`vllm_xargs`)

To benchmark baseline decode (`spec_k=0`), tuned linear DFlash2 (`spec_k=1..15`), and Tree-DFlash2 (`tree_dflash2=true`) against the **same live vLLM server** without restarting or recompiling XLA graphs:

| `vllm_xargs` Key | Type / Range | Effect |
|---|---|---|
| `spec_k` | `int` (`0 .. K_max`) | `0` sets `skip_drafts=True` (skips drafter forward completely); `1..K` clamps scheduled & updated draft tokens for that request |
| `tree_dflash2` | `bool` | Enables Tree-DFlash2 beam drafting and ancestor-masked target attention for that request |
| `tree_size` | `int` (`2 .. 64`, default `16`) | Total tree nodes `T` (root anchor + `T - 1` draft nodes) |

Implementation across the stack:
- **`vllm/v1/core/sched/tpu_spec_control.py`**: parses and clamps `vllm_xargs` per request.
- **`vllm/v1/core/sched/scheduler.py` & `output.py`**: emits `spec_control_overrides` in `SchedulerOutput`, sets `_drafts_unused -> skip_drafts=True` when all active requests have `spec_k=0`, bypasses `pad_spec_decode` for `spec_k=0`, and clamps `scheduled_spec_decode_tokens` & `update_draft_token_ids`.
- **`vllm_torchtpu/runner/tpu_runner.py`**: gates `propose_draft_token_ids` on `not scheduler_output.skip_drafts`, forwards `spec_control_overrides` to `DFlash2Proposer.configure_step_controls(...)`, and connects `DFlash2Proposer` edge confidences to `AdaptiveVerificationManager`.

## 2. Fused Quantized Drafter Optimizations

`Muse-Glimmer-1.5-30B-INT4-assistant` is a 5-layer `DFlash2DraftModel` (`fractional_q4` W4A16, `block_size=16`, `selector_rank=256`, `selector_top_k=16`, `target_layer_ids=[1, 13, 25, 37, 49]`). Three TPU-specific optimizations keep drafter overhead minimal (`~1.0–1.5 ms/step`):

1. **Fused `fractional_q4` Context-KV Projection (`dflash.py`)**:
   - Upstream leaves `_fused_kv_weight = None` for quantized drafters, which would either fail on TPU or run 5 separate QKV projections (wasting 2/3 of FLOPs on unused Q rows).
   - At load time, `DFlashProposer._maybe_build_fused_fq4_context_kv()` slices `[q_size : q_size + 2*kv_size]` from each layer's packed `qkv_proj` and concatenates them along `N` (`10240 × 6656`, bit-exact because quantization is per-row along `K`). All 5 layers' context KV projections execute in **one single W4A16 Pallas GEMM** (3× less traffic).
2. **Zero-Break Fullgraph Compilation (`dflash2.py`)**:
   - Upgrades upstream `CandidateSelector` (`@support_torch_compile`) and `DFlashGroupedConv` in-place to TPU's `@ignore_torch_compile` / FP32-exact subclasses (`dflash2_layers.py`) so `_dflash_forward_and_sample` compiles into **one contiguous XLA graph** with zero nested compile breaks.
3. **Edge-Softmax Confidence Extraction**:
   - `selector_walk_with_confidence` returns per-step transition probabilities directly from the already-computed `edges [R, 15, 16, 16]` tensor, enabling `AdaptiveVerificationManager` for DFlash2 at zero extra cost.

## 3. Tree-DFlash2 Architecture on TPU

Standard DFlash2 already computes all `16 × 16` candidate transition edges `edges [R, 15, 16, 16]` per step, then walks only a single linear chain of 15 tokens. On TPU v6e-1, verifying 16–32 tokens costs nearly the same `~10 ms` as 1 token (HBM-bandwidth-bound up to `M ≈ 304`).

`vllm_torchtpu/spec_decode/tree_dflash2.py` + `attention.py` implement:
1. **`build_dflash2_tree`**: TPU-traceable beam expansion over `edges`, selecting the `T` highest cumulative log-probability tree nodes (root 0 = anchor, `parent_idx[j] < j`, transitive `ancestor_mask [R, T, T]`).
2. **Zero-Pollution Target Attention (`_run_tree_dflash2_forward`)**:
   - Prefix KV attention via `batched_rpa` (`AttentionScope.CACHE_ONLY, return_lse=True`) → `(out_prefix, lse_prefix)` without writing sibling KV garbage into the cache.
   - Local tree attention via `tree_masked_local_attention` with `ancestor_mask` → `(out_tree, lse_tree)`.
   - Exact LSE combination via `cp_attention.merge_attn_results`.
3. **Lossless Greedy Verification (`verify_dflash2_tree_greedy`)**: walks from root 0 along matching child nodes until the first mismatch, emitting all matched tokens plus the target's bonus token — bit-for-bit identical to `spec_k=0` greedy decoding.
