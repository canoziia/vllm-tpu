# Muse Glimmer 1.5 30B W4A8 on Google TPU v6e-1

Production serving bundle for **Meta Muse Glimmer 1.5 30B INT4** (`meta-models/Muse-Glimmer-1.5-30B-INT4`) paired with its **DFlash2 5-layer draft assistant** (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`) on a single **Google TPU v6e-1 (32 GiB HBM)**.

## Model Architecture Summary

| Property | Target (`Muse-Glimmer-1.5-30B-INT4`) | Drafter (`-INT4-assistant`) |
|---|---|---|
| Architecture | `MuseGlimmerForConditionalGeneration` (30B dense + 1.8B ViT) | `DFlash2DraftModel` (5L SWA-2048) |
| Text Layers | 52 (39 SWA-2048 RoPE + 13 Global NoPE at `3,7,...,51`) | 5 (all SWA-2048 non-causal) |
| Hidden / MLP | `6656` (`26×256`) / `19968` (`78×256`) | `6656` / `19968` |
| Attention Heads | 32 Q / 2 KV (`head_dim=128`, GQA 16:1) | 32 Q / 8 KV (`head_dim=128`, GQA 4:1) |
| Vocabulary | `202,048` (untied `lm_head`) | Shared with target (zero-copy) |
| Quantization | `fractional_q4` (`uint4`, `gs=256`) → **W4A8 INT8 MXU** | `fractional_q4` (`uint4`, `gs=256`) → **W4A8 INT8 MXU** (`VLLM_TPU_FQ4_DRAFTER_W4A8=1`) |
| KV Cache | `int4_swa_bf16` (13 Global Asymmetric INT4 + 39 SWA BF16) | BF16 (5 SWA-2048 layers) |
| HBM Weight Footprint | ~15.73 GiB total (text + packed embed/lm_head + DFlash2; **1.54 GiB ViT CPU-offloaded**) | ~1.75 GiB (included) |

## Configuration

Copy `.env.example` to `.env` (never commit `.env`):

```bash
cp models/muse-glimmer-1.5/.env.example models/muse-glimmer-1.5/.env
```

Key environment variables supported by [`launch.sh`](launch.sh):

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `meta-models/Muse-Glimmer-1.5-30B-INT4` | Target model HF ID or local path |
| `DRAFT_MODEL_PATH` | `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` | DFlash2 drafter HF ID or local path |
| `KV_CACHE_DTYPE` | `int4_swa_bf16` | Hybrid 13 Global Asymmetric INT4 (`3.45 KiB/tok`) + 39 SWA BF16 (`int8_swa_bf16` also supported) |
| `VLLM_TPU_OFFLOAD_VISION` | `1` | Offloads 1.8B ViT-G/14 + adapter + projection (`3.66 GiB` BF16 / `1.54 GiB` ckpt) to CPU RAM (`0 B` TPU HBM) |
| `VLLM_TPU_VISION_ON_CPU` | `1` | Executes the offloaded 50L ViT + adapter + projection natively on multi-core host CPU (`avx512_bf16`, `0.53–3.27s` for 224–672px, strictly `0.000 GiB` TPU HBM & zero XLA compiles) |
| `VLLM_TPU_FQ4_FUSED_MLP_PREFILL` | `0` | Optional ultra-low-memory (`255–281 MiB`) `2×9984` N-split + `m_chunk=1024` fused prefill MLP (`0` uses fast `M=4096` MXU prefill at `36.4%` INT8 MFU) |
| `VLLM_KV_CACHE_LAYOUT` | `NHD` | Exact 5D packed layout for `n_kv=2, hd=128` + `tp=1` draft compat |
| `VLLM_TPU_INT8_KV_SCALES_PATH` | `models/muse-glimmer-1.5/int8_kv_scales.json` | Calibrated per-layer static INT8 K/V scales (used when `KV_CACHE_DTYPE=int8_swa_bf16`) |
| `VLLM_TPU_DECOUPLED_SWA_POOL` | `1` | Decouples Global INT4 (`3.45 KiB/tok`) and bounded SWA-2048 into independent `BlockPool`s (zero padding layers) |
| `VLLM_TPU_SWA_POOL_BLOCKS` | `600` | Bounded SWA-2048 block pool size (`4.32 GiB` for 44 SWA layers = `35` simultaneous full-window long contexts; remaining `8.08 GiB` inside `12.40 GiB` static KV dedicated to Global INT4 = **`2,453,120 tokens`**) |
| `VLLM_TPU_FQ4_DRAFTER_W4A8` | `1` | Runs the 5L DFlash2 drafter + fused context-KV projection in W4A8 INT8 MXU (2× higher compute roofline, lossless acceptance) |
| `VLLM_TPU_SPEC_MAX_CONCURRENCY` | `64` | Auto-disables DFlash2 above `c=64` (zero-regression `c=128` decode at `7,131–7,447 tok/s`) |
| `VLLM_TPU_SPEC_TOKEN_BUDGET` | `128` | Adaptive token budget scaling both verify and draft `block_size` dynamically (`K=15` for `c<=8`, `K=7` for `c<=16`, `K=3` for `c<=32`, `K=1` for `c<=64`) so `c=1..64` stay below the compute knee at `44–67 step/s` |
| `NUM_SPEC_TOKENS` | `31` | Enables both linear adaptive DFlash2 and `T=32` Tree-DFlash2 zero-restart on the same live server |
| `MAX_MODEL_LEN` | `524288` | Full 512K context × 128 concurrency directly in HBM (**`4.68×`** 512K Global capacity via CPU-hoisted SWA block tables + HBM-paged INT4 Global page tables) |
| `MAX_NUM_SEQS` | `128` | Single unified server for `c=1..64` adaptive W4A8 DFlash2/Tree-DFlash2 and `c=65..128` pure decode |
| `MAX_NUM_BATCHED_TOKENS` | `4096` | Prefill chunk ceiling (higher 8K/16K prefill throughput and `~0.9 GiB` lower peak HBM than `8192`) |
| `KV_CACHE_MEMORY_BYTES` | `13314398618` | Static `12.40 GiB` KV budget (`group_num_blocks=[19165, 600]` = **`2,453,120` Global INT4 tokens [`4.68×` 512K]** + `600` SWA blocks); skips `profile_run`, locks XLA compile cache, and holds **`29.79 / 31.24 GiB`** HBM (`1.45 GiB` free) |
| `STRUCTURED_OUTPUTS_CONFIG` | `{"backend":"auto","disable_any_whitespace":false}` | Enables xgrammar/llguidance grammar-constrained decoding (`json_schema`, `json_object`, `regex`, `choice`) right after Muse's `to=user<\|message\|>` transition (with automatic Tree-DFlash2 → linear DFlash2 fallback) |
| `VLLM_TPU_TREE_DFLASH2` | `0` | Global default for Tree-DFlash2 (overridable per request via `vllm_xargs`) |
| `VLLM_TPU_FQ4_EXACT_PREFILL` | `0` | Force exact per-group Pallas W4A8 on `M >= 4096` prefill instead of the per-channel INT8 MXU path |
| `VLLM_TPU_FQ4_W4A16` | `0` | Force target linears to W4A16 for A/B debugging against W4A8 |

## Runtime Per-Request Controls (No Restart Required)

Pass `vllm_xargs` in any `/v1/chat/completions` or `/v1/completions` payload:

```json
// Baseline decode (skip drafter completely)
{"vllm_xargs": {"spec_k": 0}}

// Linear DFlash2 with custom draft length
{"vllm_xargs": {"spec_k": 15}}

// Tree-DFlash2 with 16-node or 32-node beam tree
{"vllm_xargs": {"spec_k": 15, "tree_dflash2": true, "tree_size": 16}}
```

## Scripts & Tests

- [`launch.sh`](launch.sh) — Starts the vLLM OpenAI server on TPU v6e-1
- [`scripts/bench_w4a8_kernel.py`](scripts/bench_w4a8_kernel.py) — Standalone Pallas W4A8/W4A16 microbenchmark & block-size autotuner across all Muse Glimmer 1.5 linear shapes
- [`scripts/calibrate_int8_kv.py`](scripts/calibrate_int8_kv.py) — Per-layer p99.99 INT8 KV scale calibration for the 13 global layers
- [`scripts/verify_e2e_quality.py`](scripts/verify_e2e_quality.py) — Lossless greedy parity across `spec_k=0/8/15` and `tree_dflash2`, coherence, JSON, and prefix-cache checks
- [`tests/test_offline_suite.py`](tests/test_offline_suite.py) — Host-side syntax + bit-exact XOR-0x88/W4A8 algebra + Tree-DFlash2 greedy walk unit tests
