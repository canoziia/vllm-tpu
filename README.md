# vllm-tpu

Production vLLM serving stack for **Google TPU v6e-1 (Trillium)**, modeled after [`vllm-sm80`](../vllm-cmp170hx)'s three-branch/worktree architecture and engineered for **Meta Muse Glimmer 1.5 30B W4A8 (`fractional_q4`, INT4 weights / INT8 activations)** with DFlash2 / Tree-DFlash2 speculative decoding and Hybrid KV Cache Manager (HMA) mixed-precision INT8/BF16 KV cache.

## Repository & Branch Structure

Following the disjoint orphan-branch layout of `vllm-sm80`:

| Branch | Role | Upstream Anchor |
|---|---|---|
| `main` | Deployment scripts, manifests, microbenchmarks, profiler, monitoring, docs | — |
| `vllm` | Patched vLLM (Muse Glimmer 1.5 TPU packed gate, mixed KV recipes, runtime `spec_k` / `tree_dflash2` scheduler controls, TPU DFlash2 fallback) | `vllm-project/vllm@57b4b14e` |
| `vllm-torchtpu` | Patched TorchTPU backend (Pallas W4A8/W4A16 `fractional_q4` kernels, per-channel INT8 MXU prefill, hybrid `int8_swa_bf16` KV cache + calibrated scales, RPA `bkv=512` decode cap, fused quantized draft context KV, Tree-DFlash2) | `vllm-project/vllm-torchtpu@6b1826d5` |

Exact pinned upstream and patched commit SHAs live in [`manifests/vllm.env`](manifests/vllm.env) and [`manifests/vllm-torchtpu.env`](manifests/vllm-torchtpu.env).

## Hardware Target & Live Performance (Google TPU v6e-1)

| Metric | TPU v6e-1 Spec / Floor | Live Measured Result |
|---|---|---|
| **Cold Prefill INT8 MFU** (1,836 TOPS) | `1,836 TOPS` INT8 MXU | **`43.0%` (4K, `15,270 tok/s`) / `39.9%` (8K, `14,005 tok/s`) / `38.8%` (16K, `13,351 tok/s`)** |
| **Single-Stream Decode (`c=1, spec_k=0`)** | `1,600 GB/s` nominal (`1,364 GB/s` = `10.02 ms` measured 24L zero-compute DMA floor) | **`77.5–78.4 tok/s` (`12.76–12.90 ms/step`)** — 20%+ faster than TrillEngine (`64.7 tok/s`) |
| **Single-Stream Linear Spec (`c=1, spec_k=15`)** | 5L DFlash2 drafter (`+2.3 ms/step`) | **`239.7 tok/s` prose / `372–472 tok/s` code / `1,031 tok/s` counting** (`15.12–15.23 ms/step`) |
| **Single-Stream Tree-DFlash2 (`c=1, T=32`)** | Single-pass Pallas tree RPA + donated `0.50 ms` KV compact (`+0.33 ms` vs `lin15`) | **`543.9 tok/s` code (`+46%` vs `lin15`) / `231.4 tok/s` Raft prose (`+36%` vs `lin15`) / `1,005 tok/s` counting** (`15.52 ms/step`) |
| **Multi-Concurrency (`spec_k=0`)** | `32 GiB` HBM, hybrid `batched_rpa` (`bkv=512`), `MAX_NUM_SEQS=128` | **`2,388 tok/s` (`c=32`, 95% ret.) / `4,582 tok/s` (`c=64`, 91% ret.) / `8,043–8,351 tok/s` (`c=128`, `15.33 ms/step`, 83% ret.)** |
| **HBM KV Cache (Decoupled HMA + `int8_swa_bf16`)** | `5.93 GiB` HBM (`4.32 GiB` Global INT8 @ **`6,656 B/tok` = `6.50 KiB/tok`** + `1.61 GiB` SWA-2048) | **`696,960 Global tokens` (`5,445 blocks`, `5.32×` @ 131K)**; `120K` prompt uses `17%` KV, `320K` 4-way runs cleanly |

## Key Features

- **Custom Pallas TPU W4A8 & W4A16 `fractional_q4` Kernels**:
  - Repacks Meta's unsigned `uint4` (`q ∈ [0..15]`) once at load time via bytewise `XOR 0x88` into **K-major interleaved signed `int8` `[G, 128, N_pad]`**, feeding `pltpu.bitcast(w_p, jnp.int4).astype(jnp.int8)` in one vector op inside Pallas VMEM.
  - Fuses dynamic per-token INT8 activation quantization inside the Pallas kernel, computes the fractional zero-point correction via MXU `xgs @ wz` outside the K-group loop, pre-packs 3D scales once at load time, and achieves **`1,264–1,485 GB/s` (79–93% HBM)** on decode (beating raw Google XLA `dot_general(int8, int4)`).
  - On large compute-bound prefill (`M >= 4096`), unpacks and fuses group scales + zero-points into per-channel `[K, N] int8` (`cos = 0.99993–0.99995`), feeding a single native XLA **1,836-TOPS INT8 MXU** `dot_general` (`67.0–75.5%` per-matmul INT8 MFU, **`39.7% / 37.4% / 35.7%` end-to-end INT8 MFU** on 4K/8K/16K prompts, verified lossless on 12.7K Needle-in-Haystack).
  - Keeps `embed_tokens` (minor-dim-128 padded scales) and `lm_head` (`N` padded once to 204,800) packed 4-bit in HBM (~4 GB saved).
- **Fused Single-Graph `@support_torch_compile` + Decode RPA `bkv_sz=512` Cap**:
  - All 52 Muse Glimmer layers compile into one AOT-cached XLA module (`subgraph_0`) across 11 buckets (`[8..8192]`), boosting single-stream decode from `8.6 tok/s` eager to **`77.5 tok/s` (`12.90 ms/step`)**.
  - Capping TPU v5/v6 decode RPA to `bkv_sz = 512` cut 39-layer SWA attention **8.05×** at `c=32` (`8.11 → 1.01 ms`) and **3.0×** at `c=1` (`0.36 → 0.12 ms`), lifting multi-concurrency throughput to **`2,340 tok/s` (`c=32`)**, **`4,288 tok/s` (`c=64`)**, and **`6,335 tok/s` (`c=128`)**.
- **Decoupled Per-Group HMA + Hybrid Mixed-Precision KV Cache (`--kv-cache-dtype int8_swa_bf16`)**:
  - **Group 0 — 13 Global NoPE layers** (`3, 7, ..., 51`): calibrated static **INT8** (`512 B/tok/layer` = **`6,656 B/tok` = `6.50 KiB/tok`** total in `NHD` layout, exact 2.0× compression, `rel_l2 = 0.0043` prefill / `0.0049` decode) with its own independent `BlockPool` (`5,445 blocks = 696,960 tokens` inside `4.32 GiB` HBM, `5.32×` concurrency at `131,072` tokens).
  - **Group 1 — 44 SWA-2048 layers** (39 Target + 5 DFlash2, **BF16**): independent bounded `BlockPool` (`224 blocks = 1.61 GiB`, zero padding layers), completely decoupling fixed-window SWA memory from Global long-context capacity (`120K` prompt uses only `~17%` Global KV; `c=64` runs with `0` waiting and `2.4%` KV usage; `4×80K = 320K` unique prompts complete in `31.6s` at `10,134 tok/s`).
  - Native TPU Raiden Host-RAM offload was removed because it disabled HMA (forcing all 44 SWA layers to retain full history) without providing sparse-indexer active attention. Upstream LMCache (`LMCacheConnectorV1` / `LMCacheMPConnector`) currently hardcodes CUDA devices/events and does not support TPU yet (tracked in `LMCache/LMCache#1253`).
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
