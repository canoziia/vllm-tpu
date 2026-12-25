# vllm-tpu

Production vLLM serving stack for **Google TPU v6e-1 (Trillium)**, modeled after [`vllm-sm80`](../vllm-cmp170hx)'s three-branch/worktree architecture and engineered for **Meta Muse Glimmer 1.5 30B W4A8 (`fractional_q4`, INT4 weights / INT8 activations)** with pure-CPU 0-HBM Vision execution (`VLLM_TPU_VISION_ON_CPU=1`), statically pinned Per-Token Asymmetric **INT4 Global + BF16 SWA KV cache** (`int4_swa_bf16`, **`12.40 GiB` static → `2.93M` Global tokens = `22.32×` 131K** on 32 GiB HBM), full grammar-enforced structured outputs (`--structured-outputs-config '{"backend":"auto","disable_any_whitespace":false}'`), and adaptive DFlash2 / Tree-DFlash2 speculative decoding (`c <= 4` auto-on, `c > 4` zero-regression `c=128` decode).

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
| **Cold Prefill (`int4_swa_bf16`, `M=4096`)** | `1,836 TOPS` INT8 MXU (`bq=128, bkv_pages=8` direct-dequant INT4 Global KV) | **`12,913` (8K) / `13,729` (16K, `39.3%` MFU) / `13,015` (32K) / `11,767` (54K) / `9,992 tok/s` (100K)** (`54K` NIH `PASS=True`) |
| **Single-Stream Decode (`c=1, spec_k=0`)** | `1,600 GB/s` nominal (`1,364 GB/s` = `10.02 ms` measured 24L zero-compute DMA floor) | **`78.6 tok/s` (`12.72 ms/step`)** — 21% faster than TrillEngine (`64.7 tok/s`) |
| **Single-Stream Linear Spec (`c=1, spec_k=15`)** | 5L DFlash2 drafter (`+2.3 ms/step`) | **`185–240 tok/s` prose / `266–472 tok/s` code / `844–1,031 tok/s` counting** (`15.1–15.2 ms/step`) |
| **Single-Stream Tree-DFlash2 (`c=1, T=32`)** | Single-pass Pallas tree RPA + donated `0.50 ms` KV compact (`+0.33 ms` vs `lin15`) | **`212.6–231.4 tok/s` prose / `308–544 tok/s` code / `885–1,005 tok/s` counting** (`15.5 ms/step`) |
| **Adaptive `c<=4` & Multi-Concurrency (`c=1..128`)** | `32 GiB` HBM, `VLLM_TPU_SPEC_MAX_CONCURRENCY=4`, `MAX_NUM_SEQS=128` | **`660.8 tok/s` (`c=4` auto DFlash2, `2.01×`) / `4,644 tok/s` (`c=64`, 94% ret.) / `7,660–7,749 tok/s` (`c=128` auto vs `k0`, zero regression!)** |
| **Static HBM KV Cache (`int4_swa_bf16` + CPU ViT + Structured Outputs)** | `12.40 GiB` static (`--kv-cache-memory-bytes=13314398618`; `9.64 GiB` Global INT4 @ **`3,536 B/tok`** + `2.76 GiB` SWA-2048; ViT **`0.000 GiB`** TPU HBM) | **`2,925,568 Global tokens` (`22,856 blocks`, `22.32×` @ 131K)** + `384` SWA blocks; 22-thread pure-CPU ViT (`0.53s` 224px / `1.48s` 448px / `3.27s` 672px); structured outputs (`json_schema`, `json_object`, `regex`, `choice`, `tool_calls`, `c=16` 16/16); `benchmark-vllm.mjs` **`c=64` `4,614 tok/s` / `c=128` `7,794 tok/s`**; peak `30.68 / 31.24 GiB` under `122.7K` cold prefill + `1120px` image + `json_schema` (`0` OOM) |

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
  - **Pure-CPU 0-HBM Vision Execution (`VLLM_TPU_OFFLOAD_VISION=1`, `VLLM_TPU_VISION_ON_CPU=1`)**: mirrors `vllm-sm80`'s `VLLM_DSV41_OFFLOAD_VISION_EMBED` while executing all 50 ViT-G/14 layers + NEOX 2D RoPE + segmented SDPA + adapter + projection directly on host multi-core CPU (`avx512_bf16`, temporarily boosting OpenMP threads inside `EngineCore` from `1 -> 22`) so Vision consumes **`0.000 GiB`** TPU HBM (no weights, no XLA graphs, no high-res activation spikes) and zero per-resolution compiles (`0.53s` 224px, `1.48s` 448px, `3.27s` 672px, `4.29s` 896×672, `10.43s` 1120×1120). `merge_multimodal_embeddings` pads visual tokens to fixed power-of-two buckets (`64..4096`) on CPU before H2D.
  - **Static Pinned KV Cache + Group 0 (13 Global NoPE layers, INT4)**: mirrors `vllm-sm80`'s `--kv-cache-memory` via `--kv-cache-memory-bytes=13314398618` (`12.40 GiB` static), skipping `profile_run` and pinning exact `group_num_blocks=[22856, 384]` across restarts so XLA compile caches never invalidate. Group 0 uses our Pallas TPU **Per-Token Asymmetric INT4 (`[0..15]`)** kernel (`int4_global_kv.py`, **`3,536 B/tok` = `3.45 KiB/tok`**), holding **`22,856 blocks = 2,925,568 Global tokens` (`22.32×` 131K contexts)**. With `MAX_NUM_BATCHED_TOKENS=4096` (plus optional `VLLM_TPU_FQ4_FUSED_MLP_PREFILL=1` `255–281 MiB` chunked MLP), peak HBM stays bounded at **`30.68 / 31.24 GiB`** even under simultaneous `122.7K` cold prefill + `1120×1120` image + `json_schema`.
  - **Structured Outputs (`--structured-outputs-config '{"backend":"auto","disable_any_whitespace":false}'`)**: fixes `MuseReasoningParser` so `StructuredOutputManager` activates grammar bitmasks at the exact `to=user<|message|>` boundary (after free `to=self` CoT reasoning) without altering `DelegatingParser` tool-call routing, and auto-falls back from Tree-DFlash2 to linear DFlash2 (`spec_k=15`) when grammar constraints are active. Verified live across adversarial `choice`/`regex`/`json_object`, strict `json_schema` (`default`/`k=0`/`lin15`/`tree32`/raw `/v1/completions`/`stream=True`/`1120px` image/`c=16` 16/16), and `tool_calls`.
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
