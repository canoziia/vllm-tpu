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
| Quantization | `fractional_q4` (`uint4`, `gs=256`) → **W4A8 INT8 MXU** | `fractional_q4` (`uint4`, `gs=256`) → **W4A16** |
| KV Cache | `int8_swa_bf16` (13 Global INT8 + 39 SWA BF16) | BF16 (5 SWA-2048 layers) |
| HBM Weight Footprint | ~14.4 GB (text + packed embed/lm_head; ~15.5 GB w/ ViT) | ~1.75 GB |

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
| `KV_CACHE_DTYPE` | `int8_swa_bf16` | Hybrid 13 Global INT8 + 39 SWA BF16 (`auto` for pure BF16) |
| `VLLM_KV_CACHE_LAYOUT` | `NHD` | Exact 2.0× INT8 KV packing for `n_kv=2, hd=128` + `tp=1` draft compat |
| `VLLM_TPU_INT8_KV_SCALES_PATH` | `models/muse-glimmer-1.5/int8_kv_scales.json` | Calibrated per-layer static INT8 K/V scales |
| `VLLM_TPU_DECOUPLED_SWA_POOL` | `1` | Decouples Global INT8 (`6.5 KiB/tok`) and bounded SWA-2048 into independent `BlockPool`s (zero padding layers) |
| `VLLM_TPU_SWA_POOL_BLOCKS` | `224` | Bounded SWA-2048 block pool size (`1.61 GiB` for 44 SWA layers; remaining `4.32 GiB` dedicated to Global INT8 = `696,960 tokens`) |
| `NUM_SPEC_TOKENS` | `15` (`31` for `T=32` Tree-DFlash2) | Max DFlash2 block draft length (`block_size=16`, or `31` for `T=32` tree verification) |
| `MAX_MODEL_LEN` | `131072` | Full 128K context supported directly in HBM (`5.32×` Global concurrency) |
| `MAX_NUM_SEQS` | `64` (`ENABLE_DFLASH2=1`) / `128` (`ENABLE_DFLASH2=0`) | Auto-selected to fit 131K context + multimodal inside 31.25 GiB HBM |
| `GPU_MEMORY_UTILIZATION` | `0.88` | HBM allocation fraction (`5.93 GiB` KV = `5,445` Global INT8 blocks [`696,960 tok`] + `224` SWA blocks) |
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
