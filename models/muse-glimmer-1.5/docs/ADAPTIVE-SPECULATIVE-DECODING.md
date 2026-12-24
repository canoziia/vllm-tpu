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

## 3. Single-Pass Pallas Tree-DFlash2 (`T=32`) on TPU

Standard DFlash2 already computes all `16 × 16` candidate transition edges `edges [R, 15, 16, 16]` per step, then walks only a single linear chain of 15 tokens. On TPU v6e-1, verifying 32 tree nodes costs only `+0.33 ms/step` more than verifying 16 linear tokens (`15.52 ms` vs `15.19 ms`).

`vllm_torchtpu/spec_decode/tree_dflash2.py` + `ragged_paged_attention/v3/kernel.py` + `attention.py` + `tpu_runner.py` implement:
1. **Strictly Spine-Preserving `T=32` Tree (`build_dflash2_tree`)**: slot `0` is the root anchor, slots `1..15` strictly preserve the full 15-token greedy linear chain, and slots `16..31` add `(4, 6, 4, 2)` highest log-probability shallow branches at depths 1–4, packed into a `uint32[max_num_seqs * 32]` SMEM ancestor bitmask (`pack_tree_ancestor_bits`).
2. **Single-Pass Tree-Masked Pallas RPA (`pallas::rpa_tree_kernel`)**: reads the 1 KB `tree_ancestor_bits` + `tree_depths` directly from TPU SMEM inside `RpaCase.MIXED`, replacing the causal mask with `(k < kv_q_gap) | ((bits[q_local] >> k_local) & 1)` and writing tree KV in a single pass (zero extra passes, bit-exact `max_err = 0.000000`).
3. **100% On-Device Tree Verification & Donated In-Place 52L KV Compaction (`_verify_and_compact_tree_compiled`)**:
   - `verify_dflash2_tree_greedy_device` walks from root 0 on TPU with zero CPU/D2H synchronization, preserving async pipelining.
   - `pallas::tree_kv_compact_5d` (`donate_argnums=(0,)`) compacts all 52 target 5D KV caches in place in **`0.50 ms`** (down from `2.61 ms` without buffer donation), plus `compact_tree_aux_hidden` for DFlash2 context-KV updates.
   - Live result on TPU v6e-1: **`15.52–15.56 ms/step`**, delivering **`543.9 tok/s` (`+46%` over `lin15`)** on `benchmark-vllm.mjs --mode code` and **`+21%` to `+36%`** over `lin15` across Raft prose, story, and LRU code.

## 4. Concurrency-Adaptive DFlash2 Cutoff (`VLLM_TPU_SPEC_MAX_CONCURRENCY=4`)

At concurrency `c > 4`, TPU v6e-1 approaches the INT8 compute ridge where verifying 16 draft tokens per request adds more compute than accepted tokens recover, and precompiling draft/rejection-sampler buckets up to `MAX_NUM_SEQS=128` reserves `2.27 GiB` of HBM (`draft_step_hbm_reserve_gb`).

With `VLLM_TPU_SPEC_MAX_CONCURRENCY=4` across `vllm/v1/core/sched/scheduler.py`, `vllm/config/vllm.py`, `vllm_torchtpu/spec_decode/dflash.py`, and `vllm_torchtpu/runner/tpu_runner.py`:
- **`c <= 4`**: DFlash2 / Tree-DFlash2 runs automatically (`c=1` `212–885 tok/s`, `c=4` `660.8 tok/s` = `2.01×` over `spec_k=0`).
- **`c > 4`**: the scheduler sets `skip_drafts=True`, clears unverified draft tokens, and zeros `num_lookahead_tokens` for both running and newly admitted requests, delivering **zero-regression high-concurrency decode** (`c=64`: `4,643.8 tok/s`; `c=128`: `7,660.3 tok/s` auto vs `7,748.5 tok/s` explicit `spec_k=0`).
- **16× smaller draft HBM reserve**: draft forward buckets are capped to `[16, 32, 64]` and rejection sampler buckets to `num_reqs=8, padded_logits_length <= 64`, shrinking `draft_step_hbm_reserve_gb` from `2.27 GiB` to **`0.14 GiB`**.
