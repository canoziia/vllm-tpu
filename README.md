# vllm-tpu

Production vLLM serving stack for **Google TPU v6e-1 (Trillium)**, modeled after [`vllm-sm80`](../vllm-cmp170hx)'s three-branch/worktree architecture and engineered for **Meta Muse Glimmer 1.5 30B W4A8 (`fractional_q4`, INT4 weights / INT8 activations)** with DFlash2 / Tree-DFlash2 speculative decoding, hybrid INT8/BF16 KV cache, and native Host-RAM KV offloading.

## Repository & Branch Structure

Following the disjoint orphan-branch layout of `vllm-sm80`:

| Branch | Role | Upstream Anchor |
|---|---|---|
| `main` | Deployment scripts, manifests, microbenchmarks, profiler, monitoring, docs | — |
| `vllm` | Patched vLLM (Muse Glimmer 1.5 TPU packed gate, mixed KV recipes, runtime `spec_k` / `tree_dflash2` scheduler controls, TPU DFlash2 fallback) | `vllm-project/vllm@57b4b14e` |
| `vllm-torchtpu` | Patched TorchTPU backend (Pallas W4A8/W4A16 `fractional_q4` kernels, hybrid `int8_swa_bf16` KV cache + calibrated scales, fused quantized draft context KV, Tree-DFlash2) | `vllm-project/vllm-torchtpu@6b1826d5` |

Exact pinned upstream and patched commit SHAs live in [`manifests/vllm.env`](manifests/vllm.env) and [`manifests/vllm-torchtpu.env`](manifests/vllm-torchtpu.env).

## Hardware Target: Google TPU v6e-1 (Trillium)

| Spec | Value | Implication for Muse Glimmer 1.5 30B W4A8 |
|---|---|---|
| HBM2e Capacity | 32 GiB | Target (13.7 GB) + packed embed/lm_head (1.4 GB) + drafter (1.7 GB) ≈ 16.8 GB → ~14–15 GB left for KV & activations |
| HBM Bandwidth | 1,600 GB/s | Theoretical 1-token weight-read floor: `13.66 GB / 1,600 GB/s = 8.54 ms/step` (~10 ms/step ≈ 100 tok/s achievable) |
| INT8 MXU | 1,836 TOPS (`256×256` systolic) | `fractional_q4` `group_size=256` maps 1:1 to a single v6e MXU tile; compute-bound prefill targets 35–50% MFU |
| BF16 MXU | 918 TFLOPS | Used for attention (RPA v3), vision tower, and W4A16 drafter linears |

## Key Features

- **Custom Pallas TPU W4A8 & W4A16 `fractional_q4` Kernels**:
  - Byte-wise `weight_packed ^ 0x88` converts Meta's unsigned `uint4` (`q ∈ [0..15]`) into signed two's-complement `int4` (`q_s = q - 8 ∈ [-8..7]`) with zero unpack overhead via `jax.lax.bitcast_convert_type(..., jnp.int4)`.
  - Algebraic group-sum decomposition folds the fractional zero-point offset `(offset + 8) * scale` into a single `int8 × int4 → int32` MXU matmul per `group_size=256` block (`max_err ≈ 1.2e-13` vs exact dequantization).
  - Keeps `embed_tokens` and `lm_head` packed 4-bit in HBM (~4 GB HBM saved).
- **Hybrid Mixed-Precision KV Cache (`--kv-cache-dtype int8_swa_bf16`)**:
  - **13 Global NoPE layers** (`3, 7, ..., 51`) stored in calibrated static **INT8** (`512 B/tok/layer` in `NHD` layout with `kv_packing=4` for `num_kv_heads=2, head_dim=128` — exact 2.0× compression).
  - **39 SWA-2048 RoPE layers** kept in **BF16** (bounded 2048-token window, zero quantization drift).
- **Zero-Restart Runtime Speculative Decoding Controls (`vllm_xargs`)**:
  - `spec_k=0` disables speculation cleanly (`skip_drafts=True` skips drafter forward completely).
  - `spec_k=1..15` clamps draft depth per request on the fly.
  - `tree_dflash2=true` + `tree_size=16..64` toggles Tree-DFlash2 beam drafting + `CACHE_ONLY` prefix & local ancestor-masked attention merge without restarting vLLM.
  - Fused `fractional_q4` draft context-KV projection runs all 5 drafter layers' K/V in one single W4A16 Pallas GEMM (3× less traffic than 5 QKV projections).
- **Host-RAM KV Cache Offloading (LMCache Equivalent on TPU)**:
  - Native `TPURaidenOffloadingConnector` offloads evicted KV blocks to Colab Host RAM for fast multi-turn / shared-prefix TTFT reuse.
- **Operator-Level MFU Profiling, Benchmarks & Monitoring**:
  - Kernel microbenchmark & autotuner: [`models/muse-glimmer-1.5/scripts/bench_w4a8_kernel.py`](models/muse-glimmer-1.5/scripts/bench_w4a8_kernel.py)
  - XProf per-operator MFU & HBM-BW analyzer: [`scripts/profile-tpu-ops.py`](scripts/profile-tpu-ops.py)
  - Standard throughput/latency benchmark suite: [`scripts/benchmark-vllm.mjs`](scripts/benchmark-vllm.mjs) & [`scripts/run-standard-benchmark.sh`](scripts/run-standard-benchmark.sh)
  - Prometheus + Grafana monitoring stack: [`monitoring/`](monitoring/README.md)

## Quick Start (Google Colab TPU v6e-1)

```bash
# 1. Allocate a Colab TPU v6e-1 session
colab --auth=oauth2 new -s v6e-dev --tpu v6e1

# 2. Sync this repo + vllm/vllm-torchtpu branch patches to Colab
./scripts/sync-to-colab.sh

# 3. Bootstrap TorchTPU + vLLM + models on the TPU VM
colab --auth=oauth2 ssh -s v6e-dev -- "bash /content/vllm-tpu/scripts/setup-colab-tpu.sh"

# 4. Run kernel microbenchmark & autotuner on TPU v6e-1
colab --auth=oauth2 ssh -s v6e-dev -- \
  "python3 /content/vllm-tpu/models/muse-glimmer-1.5/scripts/bench_w4a8_kernel.py --mode both --autotune"

# 5. Calibrate INT8 KV scales for the 13 global layers
colab --auth=oauth2 ssh -s v6e-dev -- \
  "python3 /content/vllm-tpu/models/muse-glimmer-1.5/scripts/calibrate_int8_kv.py"

# 6. Launch Muse Glimmer 1.5 W4A8 server
colab --auth=oauth2 ssh -s v6e-dev -- \
  "bash /content/vllm-tpu/models/muse-glimmer-1.5/launch.sh"

# 7. Verify lossless parity & run full benchmark suite
colab --auth=oauth2 ssh -s v6e-dev -- \
  "python3 /content/vllm-tpu/models/muse-glimmer-1.5/scripts/verify_e2e_quality.py && \
   bash /content/vllm-tpu/scripts/run-standard-benchmark.sh"
```

## Documentation

- [Muse Glimmer 1.5 Deployment Guide](models/muse-glimmer-1.5/README.md)
- [W4A8 Kernels & TPU Runtime Architecture](models/muse-glimmer-1.5/docs/KERNELS-AND-RUNTIME.md)
- [Hybrid INT8/BF16 KV Cache & Raiden Host-RAM Offloading](models/muse-glimmer-1.5/docs/KV-CACHE-AND-OFFLOAD.md)
- [Dynamic `spec_k`, DFlash2 & Tree-DFlash2](models/muse-glimmer-1.5/docs/ADAPTIVE-SPECULATIVE-DECODING.md)
- [Benchmarks & Per-Operator MFU Profiling](models/muse-glimmer-1.5/docs/BENCHMARKS.md)
- [Prometheus + Grafana Monitoring](monitoring/README.md)
