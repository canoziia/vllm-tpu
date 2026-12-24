# vllm-tpu

Production vLLM serving stack for **Google TPU v6e-1 (Trillium)**, modeled after [`vllm-sm80`](../vllm-cmp170hx)'s three-branch/worktree architecture and engineered for **Meta Muse Glimmer 1.5 30B W4A8 (`fractional_q4`, INT4 weights / INT8 activations)** with static-bucketed zero-D2H CPU Vision Offload, Per-Token Asymmetric **INT4 Global + BF16 SWA KV cache** (`int4_swa_bf16`, **`2.41M` Global tokens** at `util=0.85` on 32 GiB HBM), and adaptive DFlash2 / Tree-DFlash2 speculative decoding (`c <= 4` auto-on, `c > 4` zero-regression `c=128` decode).

## Repository & Branch Structure

Following the disjoint orphan-branch layout of `vllm-sm80`:

| Branch | Role | Upstream Anchor |
|---|---|---|
| `main` | Deployment scripts, manifests, microbenchmarks, profiler, monitoring, docs | — |
| `vllm` | Patched vLLM (Muse Glimmer 1.5 TPU packed gate, CPU vision offload, `int4_swa_bf16`/`int8_swa_bf16` recipes, decoupled HMA pools, adaptive `c<=4` & runtime `spec_k` / `tree_dflash2` scheduler controls) | `vllm-project/vllm@57b4b14e` |
| `vllm-torchtpu` | Patched TorchTPU backend (Pallas W4A8/W4A16 `fractional_q4` kernels, per-channel INT8 MXU prefill, Pallas asymmetric INT4 Global KV + Tree-DFlash2 kernel, hybrid `batched_rpa` `bkv=512`, fused quantized draft context KV) | `vllm-project/vllm-torchtpu@6b1826d5` |

Exact pinned upstream and patched commit SHAs live in [`manifests/vllm.env`](manifests/vllm.env) and [`manifests/vllm-torchtpu.env`](manifests/vllm-torchtpu.env).

## Hardware Target & Live Performance (Google TPU v6e-1)

| Metric | TPU v6e-1 Spec / Floor | Live Measured Result |
|---|---|---|
| **Cold Prefill INT8 MFU** (1,836 TOPS) | `1,836 TOPS` INT8 MXU | **`37.8%` (4K, `13,336 tok/s`) / `33.8%` (8K, `11,893 tok/s`) / `30.5%` (16K)** (`int4_swa_bf16`; `43.0% / 39.9% / 38.8%` on `int8_swa_bf16`) |
| **Single-Stream Decode (`c=1, spec_k=0`)** | `1,600 GB/s` nominal (`1,364 GB/s` = `10.02 ms` measured 24L zero-compute DMA floor) | **`78.4 tok/s` (`12.76 ms/step`)** — 21% faster than TrillEngine (`64.7 tok/s`) |
| **Single-Stream Linear Spec (`c=1, spec_k=15`)** | 5L DFlash2 drafter (`+2.3 ms/step`) | **`185–240 tok/s` prose / `251–472 tok/s` code / `844–1,031 tok/s` counting** (`15.1–15.2 ms/step`) |
| **Single-Stream Tree-DFlash2 (`c=1, T=32`)** | Single-pass Pallas tree RPA + donated `0.50 ms` KV compact (`+0.33 ms` vs `lin15`) | **`212.6–231.4 tok/s` prose / `346.4–543.9 tok/s` code / `885–1,005 tok/s` counting** (`15.5 ms/step`) |
| **Adaptive `c<=4` & Multi-Concurrency (`c=1..128`)** | `32 GiB` HBM, `VLLM_TPU_SPEC_MAX_CONCURRENCY=4`, `MAX_NUM_SEQS=128` | **`660.8 tok/s` (`c=4` auto DFlash2, `2.01×`) / `4,644 tok/s` (`c=64`, 94% ret.) / `7,660–7,749 tok/s` (`c=128` auto vs `k0`, zero regression!)** |
| **HBM KV Cache (`int4_swa_bf16` + ViT Offload)** | `10.69 GiB` HBM (`util=0.85`; `7.93 GiB` Global INT4 @ **`3,536 B/tok` = `3.45 KiB/tok`** + `2.76 GiB` SWA-2048; ViT `0 B` permanent HBM) | **`2,405,248 Global tokens` (`18,791 blocks`, `18.4×` @ 131K)** + `384` SWA blocks; static-bucketed zero-D2H ViT offload (`4.6–6.0s` unseen res, `0.15s` MM cache hit, flat HBM) |

## Key Features

- **Custom Pallas TPU W4A8 & W4A16 `fractional_q4` Kernels**:
  - Repacks Meta's unsigned `uint4` (`q ∈ [0..15]`) once at load time via bytewise `XOR 0x88` into **K-major interleaved signed `int8` `[G, 128, N_pad]`**, feeding `pltpu.bitcast(w_p, jnp.int4).astype(jnp.int8)` in one vector op inside Pallas VMEM.
  - Fuses dynamic per-token INT8 activation quantization inside the Pallas kernel, computes the fractional zero-point correction via MXU `xgs @ wz` outside the K-group loop, pre-packs 3D scales once at load time, and achieves **`1,264–1,485 GB/s` (79–93% HBM)** on decode (beating raw Google XLA `dot_general(int8, int4)`).
  - On large compute-bound prefill (`M >= 4096`), unpacks and fuses group scales + zero-points into per-channel `[K, N] int8` (`cos = 0.99993–0.99995`), feeding a single native XLA **1,836-TOPS INT8 MXU** `dot_general` (`67.0–75.5%` per-matmul INT8 MFU, **`39.7% / 37.4% / 35.7%` end-to-end INT8 MFU** on 4K/8K/16K prompts, verified lossless on 12.7K Needle-in-Haystack).
  - Keeps `embed_tokens` (minor-dim-128 padded scales) and `lm_head` (`N` padded once to 204,800) packed 4-bit in HBM (~4 GB saved).
- **Fused Single-Graph `@support_torch_compile` + Decode RPA `bkv_sz=512` Cap**:
  - All 52 Muse Glimmer layers compile into one AOT-cached XLA module (`subgraph_0`) across 11 buckets (`[8..8192]`), boosting single-stream decode from `8.6 tok/s` eager to **`77.5 tok/s` (`12.90 ms/step`)**.
  - Capping TPU v5/v6 decode RPA to `bkv_sz = 512` cut 39-layer SWA attention **8.05×** at `c=32` (`8.11 → 1.01 ms`) and **3.0×** at `c=1` (`0.36 → 0.12 ms`), lifting multi-concurrency throughput to **`2,340 tok/s` (`c=32`)**, **`4,288 tok/s` (`c=64`)**, and **`6,335 tok/s` (`c=128`)**.
- **On-Demand CPU Vision Offload + Per-Token Asymmetric INT4 Global KV (`--kv-cache-dtype int4_swa_bf16`) + Decoupled HMA Pools**:
  - **Vision Tower CPU Offload (`VLLM_TPU_OFFLOAD_VISION=1`)**: mirrors `vllm-sm80`'s `VLLM_DSV41_OFFLOAD_VISION_EMBED`, moving all `3.66 GiB` of dequantized BF16 ViT-G/14 + adapter + projection weights to host RAM after loading (`total_hbm_used_gb`: `19.39 -> 15.73 GiB`, `0 B` permanent HBM). Uses static TPU token buckets `(256, 1024, 2304, 4096, 8192)` + `fixed_cu_len=128` (eliminating per-resolution ~20s XLA recompiles and HBM growth) and zero-D2H immutable CPU weight snapshots with double-buffered H2D streaming (`4.6–6.0s` for arbitrary unseen resolutions, `0.15–0.24s` on MM cache hit, flat `tpu-info` HBM across 15 diverse resolutions + `19.6K` prefill + `c=128`).
  - **Group 0 — 13 Global NoPE layers** (`3, 7, ..., 51`): custom Pallas TPU **Per-Token Asymmetric INT4 (`[0..15]`)** kernel (`int4_global_kv.py`) storing packed 4-bit K/V and co-located `bf16` `(scale, min)` in `(num_pages, 136, 1, 1, 128)` `int16` pages (**`3,536 B/tok` = `3.45 KiB/tok`**, `1.88×` smaller than INT8) with single-pass Tree-DFlash2 bitmask support and donated in-place `tree_kv_compact_int4`. Inside `10.69 GiB` KV HBM (`util=0.85`, `4.68 GiB` cap headroom), Group 0 holds **`18,791 blocks = 2,405,248 Global tokens` (`18.4×` 131K contexts)**.
  - **Group 1 — 44 SWA-2048 layers** (39 Target + 5 DFlash2, **BF16**): independent bounded `BlockPool` (`384 blocks = 2.76 GiB`, zero padding layers), supporting full lossless 2,048-token sliding windows across 128 concurrent requests or 22 simultaneous 128K decodes.
  - **Adaptive `c <= 4` DFlash2 (`VLLM_TPU_SPEC_MAX_CONCURRENCY=4`)**: keeps `draft_step_hbm_reserve_gb` at **`0.14 GiB`** (`16×` smaller than `2.27 GiB`), speeds up `c=1..4` (`660.8 tok/s` at `c=4`), and automatically turns off DFlash2 above `c=4` for zero-regression `c=64` (`4,644 tok/s`) and `c=128` (`7,660 tok/s` auto vs `7,749 tok/s` `spec_k=0`).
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
./scripts/sync-to-colab.sh v6e-dev

# 3. Bootstrap TorchTPU + vLLM + models on the TPU VM
colab --auth=oauth2 ssh -s v6e-dev -- "bash /content/vllm-tpu/scripts/setup-colab-tpu.sh"

# 4. Run kernel microbenchmark on TPU v6e-1
colab --auth=oauth2 ssh -s v6e-dev -- \
  "/content/venv/bin/python /content/vllm-tpu/models/muse-glimmer-1.5/scripts/bench_w4a8_kernel.py --mode both --drafter"

# 5. Calibrate INT8 KV scales for the 13 global layers
colab --auth=oauth2 ssh -s v6e-dev -- \
  "/content/venv/bin/python /content/vllm-tpu/models/muse-glimmer-1.5/scripts/calibrate_int8_kv.py"

# 6. Launch Muse Glimmer 1.5 W4A8 server (DFlash2 K=15, MAX_NUM_SEQS=64; or ENABLE_DFLASH2=0 for MAX_NUM_SEQS=128)
colab --auth=oauth2 ssh -s v6e-dev -- \
  "bash /content/vllm-tpu/models/muse-glimmer-1.5/launch.sh"

# 7. Verify lossless parity & run full benchmark suite
colab --auth=oauth2 ssh -s v6e-dev -- \
  "/content/venv/bin/python /content/vllm-tpu/models/muse-glimmer-1.5/scripts/verify_e2e_quality.py && \
   bash /content/vllm-tpu/scripts/run-standard-benchmark.sh"
```

## Documentation

- [Muse Glimmer 1.5 Deployment Guide](models/muse-glimmer-1.5/README.md)
- [W4A8 Kernels & TPU Runtime Architecture](models/muse-glimmer-1.5/docs/KERNELS-AND-RUNTIME.md)
- [Hybrid INT8/BF16 KV Cache & HMA Architecture](models/muse-glimmer-1.5/docs/KV-CACHE-AND-OFFLOAD.md)
- [Dynamic `spec_k`, DFlash2 & Tree-DFlash2](models/muse-glimmer-1.5/docs/ADAPTIVE-SPECULATIVE-DECODING.md)
- [Benchmarks & Per-Operator MFU Profiling](models/muse-glimmer-1.5/docs/BENCHMARKS.md)
- [Prometheus + Grafana Monitoring](monitoring/README.md)
