# Benchmarks & Per-Operator MFU Profiling (Google TPU v6e-1)

All measurements below were collected live on **Google Colab TPU v6e-1 (Trillium)** (`tpu-v6e1`, `32 GiB HBM`, `1,600 GB/s HBM`, `1,836 TOPS INT8`, `918 TFLOPS BF16`, `256×256` systolic MXU) running **Meta Muse Glimmer 1.5 30B W4A8 (`fractional_q4`, INT4 weights / INT8 activations)** with:
- Fused single-graph `@support_torch_compile` 52-layer backbone (`subgraph_0`, 11 token buckets `[8..8192]`)
- Custom Pallas TPU K-major interleaved `XOR 0x88` + `pltpu.bitcast(int4)->int8` W4A8/W4A16 kernels (in-kernel activation quantization, MXU zero-point matmul, load-time 3D scale pre-packing)
- Pallas per-channel INT8 unpack + native XLA **1,836-TOPS INT8 MXU** prefill path for `M >= 4096`
- Pure-CPU 0-HBM Vision execution (`VLLM_TPU_OFFLOAD_VISION=1`, `VLLM_TPU_VISION_ON_CPU=1`, `0.000 GiB` TPU HBM, `0.53–3.27s` for 224–672px on 22-thread `avx512_bf16`, zero XLA compiles) + static power-of-two `merge_multimodal_embeddings`
- Statically pinned hybrid KV cache: **`--kv-cache-dtype int4_swa_bf16 --kv-cache-memory-bytes 13314398618`** (`12.40 GiB` static → **`2,925,568` Global INT4 tokens = `22.32×` 131K** + `384` SWA-2048 BF16 blocks) with `MAX_NUM_BATCHED_TOKENS=4096` and **`--structured-outputs-config '{"backend":"auto","disable_any_whitespace":false}'`** (and optional `255–281 MiB` `VLLM_TPU_FQ4_FUSED_MLP_PREFILL=1` chunked MLP)
- Adaptive DFlash2 (`VLLM_TPU_SPEC_MAX_CONCURRENCY=4`, `draft_step_hbm_reserve_gb=0.14 GiB`) + zero-restart `vllm_xargs` (`spec_k`, `tree_dflash2`, `tree_size`)

> **Primary Prefill MFU Metric**: Because Muse Glimmer 1.5 runs in **W4A8 (INT4 weights / INT8 activations)** on TPU v6e's **1,836 TOPS INT8** systolic MXU, all prefill MFU numbers below are reported against **1,836 TOPS INT8**.

---

## Summary vs. Targets (TPU v6e-1)

| Metric | Target | Silicon Roofline (TPU v6e-1) | Measured Live (TPU v6e-1) |
|---|---|---|---|
| **Cold Prefill INT8 MFU (4K / 8K / 16K)** | **35–50% INT8 MFU** | `1,836 TOPS` INT8 MXU | **`43.0%` (4K, `15,270 tok/s`) / `39.9%` (8K, `14,005 tok/s`) / `38.8%` (16K, `13,351 tok/s`)** |
| **Single-Stream Decode `c=1, spec_k=0`** | ~100 tok/s / ~10 ms | `8.55 ms` nominal peak / **`10.02 ms` measured 24L zero-compute DMA floor (`1,364 GB/s`)** | **`77.5–78.4 tok/s` (`12.76–12.90 ms/step`)** — **20%+ faster than TrillEngine (`64.7 tok/s`, `15.45 ms`)** |
| **Single-Stream Linear Spec `c=1, spec_k=15` (Prose)** | **200+ tok/s** | Minimal step delta (`+2.3 ms`) | **`239.7 tok/s`** (`15.20 ms/step`, `3.62` tok/step, **3.09×**) |
| **Single-Stream Linear Spec `c=1, spec_k=15` (Code / Counting)** | — | — | **`372.4–471.7 tok/s` code / `1,031.0 tok/s` counting** (`15.12–15.24 ms/step`) |
| **Single-Stream Tree-DFlash2 `c=1, T=32`** | Net-positive over `lin15` | Single-pass Pallas tree RPA + donated `0.50 ms` KV compact (`+0.33 ms` vs `lin15`) | **`543.9 tok/s` (`8.33 t/st`, `+46%` vs `lin15` on `code`) / `231.4 tok/s` (`+36%` on Raft prose) / `1,004.8 tok/s` counting** (`15.52–15.56 ms/step`) |
| **Multi-Concurrency `c = 4 / 64 / 128` (Unified Adaptive Server)** | **7,500+ tok/s** at `c=128` | `VLLM_TPU_SPEC_MAX_CONCURRENCY=4` + `int4_swa_bf16` | **`660.8 tok/s` (`c=4` auto DFlash2, `2.01×`) / `4,644 tok/s` (`c=64`, 94% ret.) / `7,660 tok/s` auto (`7,749` `k0`, zero regression at `c=128`; `8,351 tok/s` on `int8_swa_bf16`)** |
| **Active HBM KV Capacity & Long Prefill (`int4_swa_bf16` + CPU ViT + Structured Outputs)** | Static max 128K capacity + flat long prefill + grammar-enforced outputs | `12.40 GiB` static KV (`3.45 KiB/tok` Global INT4, `bq=128, bkv_pages=8` direct-dequant + `B=8` batched-DMA `bkv_pages=4` decode) | **`2,925,568` Global tokens (`22,856` blocks, `22.32×` @ 131K) + `384` SWA blocks**; `benchmark-vllm.mjs` cold prefill **`12,043` (4K) / `12,618` (8K) / `12,547` (16K) / `12,808` (32K, `37.0%` MFU) / `10,996–11,342 tok/s` (64K)** (`54K` NIH `PASS=True`); **`c=64` `4,614 tok/s` / `c=128` `7,794 tok/s`** (`spec_k=0`: `7,724`); 13/13 structured-output checks (`c=16` 16/16, adversarial `choice`/`regex`/`json_object`, `1120px` image + strict schema); peak `30.68 / 31.24 GiB` under `122.7K` cold prefill + `1120px` image + `json_schema` (`0` OOM) |

---

## 1. Optimization Progression (Live TPU v6e-1)

| Stage | Key Optimization | `c=1 spec_k=0` | `c=32 spec_k=0` (Retention) | `c=128 spec_k=0` | 4K / 8K / 16K Cold Prefill **INT8 MFU** |
|---|---|---:|---:|---:|---:|
| 0. Initial bring-up | Eager `MuseGlimmerModel` (406 `tt_jit_*` launches/step) | `8.6 tok/s` (`175 ms`) | — | — | — |
| 1. Single-graph compile | `@support_torch_compile` 52L `subgraph_0` + cached INT8 KV scales | `73.7 tok/s` (`13.57 ms`) | `1,436 tok/s` (`57%`) | — | `19.5%` (`6,752 tok/s`) |
| 2. 3D scales + single-K-tile | Pre-packed 3D scales, fused `x_scale` epilogue, padded `embed_tokens` | `76.0 tok/s` (`13.15 ms`) | `1,553 tok/s` (`62%`) | — | `21.6%` (`7,464 tok/s`) |
| 3. Interleaved `bitcast` + MXU prefill + RPA `bkv=512` | `XOR 0x88` + `pltpu.bitcast`, in-kernel quant, MXU ZP, per-channel INT8 MXU prefill (`M>=4096`), RPA decode `bkv_sz=512` | `77.52 tok/s` (`12.90 ms`) | `2,340 tok/s` (`92.1%`) | `6,335 tok/s` (`64%`) | `39.7%` / `37.4%` / `35.7%` |
| 4. Fused SwiGLU + 3D `qk_norm`/RoPE + Hybrid `batched_rpa` (`bkv=512`) + Single-Pass Donated `Tree32` | Single-dot fused `gate_up + SiLU*up` (`half_bn=768`), zero-buffer 3D FP32 `qk_norm+RoPE` (`as_strided=0`), compile-time hybrid RPA (`M<=32 -> rpa_v3`, `M>=64 -> batched_rpa` with TPU v6e `decode_max_bkv_sz=512`), `o_proj bn=1664`, `qkvg bn=2176`, single-pass `rpa_tree_kernel` + donated `pallas::tree_kv_compact_5d` (`15.52 ms/step`) | **`77.5–78.4 tok/s` (`12.76–12.90 ms`)** | **`2,388 tok/s` (`95.2%`)** | **`8,043 tok/s` SSE / `8,351 tok/s` batched (`83.2%`)** | **`43.0%` / `39.9%` / `38.8%`** |
| 5. `512K × 128` Hoisted SWA + HBM INT4 Page Tables + W4A8 Adaptive-`K(c)` DFlash2 + Verify `batched_rpa` (`b=8, q=8, k=512`) | CPU-hoisted SWA active-window block-table compaction (`32 KiB`, eliminating `3.88 ms/step` of 39-layer gathers), HBM-paged INT4 Global page tables (`512K × 128`, `0.0` bit-exact), W4A8 drafter (`VLLM_TPU_FQ4_DRAFTER_W4A8=1`), adaptive `K(c)` (`VLLM_TPU_SPEC_TOKEN_BUDGET=256`, `K=15/7/3` up to `c=64`), verify-tuned `batched_rpa` (`41.19 ms -> 2.70 ms` across 39L SWA, **15.3× faster**, `0.0` diff) | **`78.7 tok/s` (`12.71 ms` `k=0`) / `243–293 tok/s` prose / `392–407 tok/s` code** | **`2,380` (`k=0`) → `2,988–3,634 tok/s` prose / `4,342 tok/s` code** | **`7,131–7,447 tok/s`** (`512K`, `600` SWA blocks, `29.79 / 31.24 GiB` HBM) | **`11,710–12,090 tok/s` (`34.9%` INT8 MFU)** |

### 1B. `512K × 128` Adaptive W4A8 DFlash2 Concurrency Sweep (`benchmark-vllm.mjs`, `300` tok/req, `VLLM_TPU_SPEC_TOKEN_BUDGET=256, MAX_C=64`)

| Concurrency | `spec_k=0` Pure Decode (`full_batch`) | Adaptive W4A8 `prose` (`full_batch`) | Adaptive W4A8 `code` (`full_batch`) | `prose` vs `k=0` | `code` vs `k=0` | Active `K` / Notes |
|---:|---:|---:|---:|---:|---:|---|
| **`c=1`** | `78.7 tok/s` (`12.71 ms`) | **`177–243 tok/s`** (`tree32`: **`293.4 tok/s`**) | **`371–392 tok/s`** (`tree32`: **`405.4 tok/s`**) | **`2.25–3.73×`** | **`4.71–5.15×`** | `K=15` (`14.93 ms`) / `T=32` (`15.68 ms`) |
| **`c=4`** | `312.8 tok/s` (`12.86 ms`) | **`766.6 tok/s`** (`190.5/req`, `16.35 ms`) | **`1,502.1 tok/s`** (`311.7/req`, `16.59 ms`) | **`2.45×`** | **`4.80×`** | `K=15` (`64` tok) |
| **`c=8`** | `622.1 tok/s` (`12.90 ms`) | **`1,269.5 tok/s`** (`137.0/req`, `18.96 ms`) | **`2,235.2 tok/s`** (`288.5/req`, `19.20 ms`) | **`2.04×`** | **`3.59×`** | `K=15` (`128` tok) |
| **`c=16`** | `1,224.1 tok/s` (`13.09 ms`) | **`1,609.7 tok/s`** (`K=3`: **`1,853.8 tok/s`**) | **`2,889.9 tok/s`** (`179.2/req`, `32.03 ms`) | **`1.32–1.51×`** | **`2.36×`** | `K=15` (`256` tok) |
| **`c=32`** | `2,380.4 tok/s` (`13.70 ms`) | **`2,987.8 tok/s`** (`K=3`: **`3,633.6 tok/s`**) | **`4,341.7 tok/s`** (`127.7/req`, `35.30 ms`) | **`1.26–1.53×`** | **`1.82×`** | `K=7` (`256` tok; `K=3`: `128` verify) |
| **`c=64`** | `4,515.6 tok/s` (`19.02 ms`) | **`4,338.6 tok/s`** (`56.5/req`, `41.97 ms`) | **`5,653.4 tok/s`** (`78.2/req`, `42.08 ms`) | **`0.96×`** | **`1.25×`** | `K=3` (`256` tok) |
| **`c=128`** | **`7,131–7,447 tok/s`** | *(auto `K=0`)* **`7,131–7,447 tok/s`** | *(auto `K=0`)* **`7,131–7,447 tok/s`** | **`1.00×`** | **`1.00×`** | `K=0` auto-off (`29.79 / 31.24 GiB` HBM) |

---

## 2. Sustained TPU v6e-1 Silicon Floor (24-Layer / 3.3 GB Device-Only Benchmark)

To eliminate on-chip cache / HBM3e row-buffer reuse, all microbenchmarks below sweep **24 independent `gate_up` layers (3.3 GB)** or **6 independent `lm_head` layers (4.2 GB)** using `run24 - run12` device-only timing:

| Measurement (3.3–4.2 GB Sustained Streaming) | Latency / Layer | Sustained HBM BW | % of 1,600 GB/s | Projected 52L + `lm_head` |
|---|---:|---:|---:|---:|
| Nominal datasheet peak (theoretical) | `85.7 µs` (`gate_up`) | `1,600 GB/s` | `100.0%` | `8.55 ms` |
| **Pure zero-compute Pallas 3D DMA ceiling** | **`97.4 µs`** (`132.9 MB`) | **`1,364 GB/s`** | **`85.2%`** | **`10.02 ms` (zero-compute floor)** |
| **Raw Google XLA `dot_general(int8, int4)`** (zero scales/zp/quant) | `112.2 µs` (`132.9 MB`) | `1,185 GB/s` | `74.0%` | `11.53 ms` |
| Google `fp8_skinny`-style `make_async_copy` `RING-K` (`nbuf=4`) | `115.2 µs` (`137.1 MB`) | `1,190 GB/s` | `74.3%` | `~11.6 ms` |
| **Our Fused Pallas W4A8 (`gate_up`, `bn=1664, g=26`)** | **`108.4 µs`** (`137.1 MB`) | **`1,264 GB/s`** | **`79.0%`** | `5.64 ms` (52L `gate_up`) |
| **Our Fused Pallas W4A8 (`down_proj`, `bn=6656, g=6`)** | **`52.9–54.6 µs`** (`68.5 MB`) | **`1,255–1,295 GB/s`** | **`78.4–81.0%`** | `2.75–2.84 ms` (52L `down_proj`) |
| **Our Fused Pallas W4A8 (`qkvg`, `bn=2176, g=26`)** | **`20.4 µs`** (`29.9 MB`) | **`1,463 GB/s`** | **`91.4%`** | `1.06 ms` (52L `qkvg`) |
| **Our Fused Pallas W4A8 (`o_proj`, `bn=6656, g=16`)** | **`10.5 µs`** (`14.1 MB`) | **`1,337 GB/s`** | **`83.5%`** | `0.55 ms` (52L `o_proj`) |
| **Our Fused Pallas W4A8 (`lm_head`, `bn=4096, g=26`, 4.2 GB)** | **`518.2 µs`** (`702.9 MB`) | **`1,356 GB/s`** | **`84.8%`** | `0.52 ms` (1× `lm_head`) |

Our fused W4A8 kernel beats raw Google XLA `dot_general(int8, int4)` despite including dynamic per-token INT8 activation quantization, per-group scales, and fractional zero-point correction — totaling **`10.55 ms`** for all 52L + `lm_head` matmuls (`95%` of the zero-compute DMA floor).

---

## 3. XProf Per-Operator Step Latency, HBM BW & INT8 MFU Breakdown

Captured live from vLLM's `/start_profile` → `/stop_profile` XPlane protobuf traces (`*.xplane.pb`, strictly `XLA Ops` track) on `TPU:0`.

### 3A. Single-Stream Decode (`c = 1, spec_k = 0`, `M = 8`, `12.90 ms/step` end-to-end)

| Operator Category | Count / Step | Time / Step | Share | Effective HBM BW |
|---|---:|---:|---:|---:|
| `fq4_w4a8` `gate_up` (`m8_n1664_g26`) | 52 | `5.746 ms` (`113.3 µs`) | 44.5% | `1,210 GB/s` (75.6%) |
| `fq4_w4a8` `down_proj` (`m8_n6656_g6`) | 52 | `3.096 ms` (`61.1 µs`) | 24.0% | `1,121 GB/s` (70.1%) |
| `fq4_w4a8` `qkvg` (`m8_n2176_g26`) | 52 | `1.039 ms` (`20.5 µs`) | 8.1% | `1,458 GB/s` (91.1%) |
| `fq4_w4a8` `o_proj` (`m8_n6656_g16`) | 52 | `0.822 ms` (`16.2 µs`) | 6.4% | `870 GB/s` (54.4%) |
| `fq4_w4a8` `lm_head` (`m8_n4096_g26`) | 1 | `0.556 ms` (`555.7 µs`) | 4.3% | `1,265 GB/s` (79.1%) |
| RPA Attention (`bkv=512`: 39 SWA BF16 + 13 Global INT8) | 52 | **`0.117 ms`** (`2.3 µs`/layer) | 0.9% | **3.0× faster** than `bkv=16384` |
| XLA Fusions (RMSNorm, RoPE, SiLU, Sigmoid-Gate) + copies + sampling + host | — | `~1.52 ms` | 11.8% | — |
| **Total End-to-End Step (`c = 1, spec_k = 0`)** | — | **`12.90 ms/step` (`77.52 tok/s`)** | **100%** | **~1,215 GB/s matmul** |

### 3B. High-Concurrency Decode (`c = 64, spec_k = 0`, `M = 64`, `bn = 1664, acc_bf16 = True`)

| Operator Category | Count / Step | Time / Step | Effective HBM BW | Notes |
|---|---:|---:|---:|---|
| `fq4_w4a8` `gate_up` (`m64_n1664_g26`) | 52 | **`4.862 ms`** (`93.5 µs`) | **`1,466 GB/s` (91.6%)** | Zero slowdown vs `c=1` |
| `fq4_w4a8` `down_proj` (`m64_n6656_g6`) | 52 | **`2.439 ms`** (`46.9 µs`) | **`1,461 GB/s` (91.3%)** | Zero slowdown vs `c=1` |
| `fq4_w4a8` `qkvg` (`m64_n2176_g26`) | 52 | **`1.212 ms`** (`23.3 µs`) | **`1,283 GB/s` (80.2%)** | — |
| `fq4_w4a8` `o_proj` (`m64_n3328_g16`) | 52 | **`0.629 ms`** (`12.1 µs`) | **`1,165 GB/s` (72.8%)** | — |
| `fq4_w4a8` `lm_head` (`m64_n4096_g26`) | 1 | **`0.473 ms`** (`473.2 µs`) | **`1,485 GB/s` (92.8%)** | — |
| **All 52L + `lm_head` Matmuls at `c = 64`** | **209** | **`9.615 ms`** | **`1,422 GB/s` (88.9%)** | Fully HBM-saturated |

### 3C. Cold Prefill (`8,138` Tokens on `M = 8192` Bucket — `604.80 ms` Device Op Time!)

Pallas per-channel INT8 unpack + native XLA **1,836-TOPS INT8 MXU** `dot_general` (`VLLM_TPU_FQ4_EXACT_PREFILL=0`):

| Operator | Count / Chunk | Time / Chunk | Share | Achieved Compute | **INT8 MFU (1,836 TOPS)** |
|---|---:|---:|---:|---:|---:|
| `gate_up` XLA INT8 MXU (`dot` + fused epilogue) + Pallas unpack | 52 | `155.71 + 14.47 = 170.18 ms` (`3.27 ms`/L) | 28.1% | **`1,330 TOPS`** | **`72.4%`** |
| `down_proj` XLA INT8 MXU + Pallas unpack | 52 | `84.6 + 7.46 = 92.06 ms` (`1.77 ms`/L) | 15.2% | **`1,229 TOPS`** | **`67.0%`** |
| `qkvg` XLA INT8 MXU + Pallas unpack | 52 | `35.68 + 3.2 = 38.88 ms` (`0.75 ms`/L) | 6.4% | **`1,386 TOPS`** | **`75.5%`** |
| `o_proj` Fused Pallas W4A8 (`m512_n3328_g16`) | 52 | `27.00 ms` (`0.52 ms`/L) | 4.5% | **`860 TOPS`** | **`46.8%`** |
| RPA Attention — 39 SWA-2048 BF16 (`RPAm`) | 39 | `58.03 ms` (`1.49 ms`/L) | 9.6% | — | — |
| RPA Attention — 13 Global INT8 (`RPAm`) | 13 | `33.21 ms` (`2.55 ms`/L) | 5.5% | — | — |
| XLA Fusions (RMSNorm, RoPE, SiLU, INT8 act quant `clamp_convert`/`abs_reduce`, layout) | — | `185.44 ms` | 30.7% | — | — |
| **Total `8,138`-Token Prefill Chunk (Device)** | — | **`604.80 ms`** (`629 ms` E2E TTFT) | **100%** | **`718.8 TOPS` HW** | **`39.2%` HW / `37.4%` E2E** |

---

## 4. End-to-End Serving Benchmarks (`scripts/benchmark-vllm.mjs`)

### 4A. Single-Stream Decode (`c = 1`, 500 output tokens, zero-restart `vllm_xargs`)

| Mode (`vllm_xargs`) | Workload | Throughput (tok/s) | Step Latency | Accepted Tok/Step | Speedup vs `spec_k=0` |
|---|---|---:|---:|---:|---:|
| `{"spec_k": 0}` | Baseline | **`77.52 tok/s`** | **`12.90 ms`** | `1.00` | `1.00×` |
| `{"spec_k": 4}` | Prose | **`214.30 tok/s`** | `15.26 ms` | `3.24` | `2.76×` |
| `{"spec_k": 15}` (DFlash2) | **Prose** (`benchmark-vllm.mjs`) | **`239.7 tok/s`** | **`15.20 ms`** | `3.62` | **`3.09×`** |
| `{"spec_k": 15}` (DFlash2) | **Code** (`benchmark-vllm.mjs`) | **`372.4–471.7 tok/s`** | **`15.23 ms`** | `5.62–7.25` | **`4.81–6.08×`** |
| `{"spec_k": 15}` (DFlash2) | **Counting** (`benchmark-vllm.mjs`) | **`1,031.0 tok/s`** | **`15.12 ms`** | **`15.15`** | **`13.30×`** |
| `{"tree_dflash2": true, "tree_size": 32}` | **Code** (`benchmark-vllm.mjs`) | **`543.9 tok/s`** | **`15.55 ms`** | **`8.33`** | **`7.02×` (`+46%` vs `lin15`)** |
| `{"tree_dflash2": true, "tree_size": 32}` | **Counting** (`benchmark-vllm.mjs`) | **`1,004.8 tok/s`** | **`15.52 ms`** | **`15.15`** | **`12.96×`** |
| `{"tree_dflash2": true, "tree_size": 32}` | **Suite B (Raft prose / Story / LRU code / Counting, 256 tok)** | **`231.4 / 167.7 / 304.8 / 909.3 tok/s`** | **`15.49–15.58 ms`** | **`3.59 / 2.60 / 4.72 / 14.17`** | **`+36% / +21% / +31% / +3%` vs `lin15`** |

*Tree-DFlash2 Note*: Replacing the earlier 4-pass attention (`27.74 ms/step`) with single-pass Pallas `rpa_tree_kernel` (1 KB SMEM `uint32` ancestor bitmask), strictly spine-preserving `T=32` trees, and donated in-place `pallas::tree_kv_compact_5d` (`2.61 ms -> 0.50 ms`) slashed `tree32` step time to **`15.52–15.56 ms/step`** — only **`+0.33 ms`** over linear `lin15` (`15.19 ms/step`). Launch with `NUM_SPEC_TOKENS=31 VLLM_TPU_TREE_SIZE=32` to toggle `spec_k=0`, `spec_k=15`, and `tree_dflash2=true` (`T=32`) dynamically on the same live server.

### 4B. Multi-Concurrency Scaling (`c = 1 → 128`, 256 output tokens/request)

Measured live with RPA decode `bkv_sz = 512` (`ENABLE_DFLASH2=0 MAX_NUM_SEQS=128` for `spec_k=0` up to `c=128`; `ENABLE_DFLASH2=1 MAX_NUM_SEQS=64` for `spec_k=4`):

| Concurrency | `spec_k=0` Aggregate | `spec_k=0` Steady Per-Stream | Per-Stream Retention | `spec_k=4` Aggregate |
|---:|---:|---:|---:|---:|
| **`c = 1`** | `77.5 tok/s` | `77.5 tok/s` (`12.90 ms`) | `100.0%` | `214.3 tok/s` |
| **`c = 8`** | `612.1 tok/s` | `76.4 tok/s` (`13.10 ms`) | **`98.6%`** | **`1,188.0 tok/s`** |
| **`c = 16`** | `1,203.4 tok/s` | `74.8 tok/s` (`13.37 ms`) | **`96.6%`** | **`2,112.3 tok/s`** |
| **`c = 32`** | `2,339.7 tok/s` | `71.3 tok/s` (`13.68 ms`) | **`92.1%`** | **`2,430.7 tok/s`** |
| **`c = 64`** | **`4,287.7 tok/s`** | **`63.5 tok/s`** (`14.9 ms` batch) | **`82.0%`** | — |
| **`c = 128`** | **`6,335.3 tok/s`** | **`49.5 tok/s`** (`20.2 ms` batch) | **`63.9%`** | — |

At `c = 128`, our stack outperforms TrillEngine on the same model and chip in both aggregate throughput (`6,335` vs `~5,500 tok/s`) and per-stream rate (`49.5` vs `~43 tok/s`), while retaining `92.1%` speed at `c = 32` and `82.0%` at `c = 64`.

### 4C. Cold Prefill Scaling & **INT8 MFU** (`c = 1, spec_k = 0`)

| Prompt Length | Bucket | End-to-End TTFT | Prefill Throughput | **End-to-End INT8 MFU (1,836 TOPS)** |
|---:|---:|---:|---:|---:|
| **`4,064` tok** | **`4096`** | **`0.295 s`** | **`13,765.0 tok/s`** | **`39.7%`** |
| **`8,138` tok** | **`8192`** | **`0.629 s`** | **`12,940.1 tok/s`** | **`37.4%`** |
| **`16,230` tok** | **`2×8192`** | **`1.313 s`** | **`12,361.7 tok/s`** | **`35.7%`** |

---

## 5. Production Stack (`int4_swa_bf16` + Vision CPU Offload + Adaptive `c <= 4` DFlash2)

Measured live on TPU v6e-1 (`GPU_MEMORY_UTILIZATION=0.88`, `MAX_NUM_SEQS=128`, `MAX_MODEL_LEN=131072`, `VLLM_TPU_OFFLOAD_VISION=1`, `VLLM_TPU_SPEC_MAX_CONCURRENCY=4`, `VLLM_TPU_SWA_POOL_BLOCKS=384`):

- **HBM Budget**: `total_hbm_used_gb = 15.73 GiB` (down `-3.66 GiB` via Vision CPU Offload), `draft_step_hbm_reserve_gb = 0.14 GiB` (`16×` smaller), `total_hbm_avail_gb = 11.62 GiB` → **`21,014` Global INT4 blocks (`2,689,792` Global tokens, `20.5×` 131K) + `384` SWA BF16 blocks**.
- **Single-Stream SSE (`c=1`)**: `k0 = 78.4 tok/s` (`12.76 ms/step`); `prose_low` `lin15 = 184.8` / `tree32 = 212.6 tok/s`; `code_lru` `lin15 = 250.5` / `tree32 = 346.4 tok/s`; `counting` `lin15 = 844.1` / `tree32 = 885.2 tok/s`.
- **Adaptive Concurrency Scaling (`c = 1 → 128`, single unified server)**:
  - `c = 4`: `k0 = 328.1 tok/s` → **`auto = 660.8 tok/s`** (`2.01×`, DFlash2 auto-on)
  - `c = 64`: **`auto = 4,643.8 tok/s`** (`13.78 ms/step`, `72.6 tok/s/req`, DFlash2 auto-off)
  - `c = 128`: **`auto = 7,660.3 tok/s`** (`16.71 ms/step`) vs `k0 = 7,748.5 tok/s` (`16.52 ms/step`) — **zero regression (`98.9%` parity)**
- **Cold Prefill (`int4_swa_bf16`, 1,836 TOPS INT8 MFU)**: `4K (3,856 tok) = 289.2 ms` (`13,336 tok/s`, **`37.8%` MFU**); `8K (7,696 tok) = 647.1 ms` (`11,893 tok/s`, **`33.8%` MFU**); `16K (15,376 tok) = 1,443.7 ms` (`10,651 tok/s`, **`30.5%` MFU**).
- **On-Demand Vision Inference (`0 B` permanent HBM)**: `224×224` PNG recognized accurately (`"A red square on a blue background."`) in **`0.18s`** via layer-by-layer H2D streaming.
- **45,194-Token Needle-in-Haystack (`int4_swa_bf16`)**: exact retrieval of `'AURORA-7492'` across 45K context (`7.73s` total incl. reasoning + output).

---

## 6. Hybrid INT8/BF16 KV Cache Accuracy & Calibration (`int8_swa_bf16`)

- **Mosaic RPA INT8 Kernel Accuracy** (sign-extended 4×-packed `int8` bytes via 32-bit shifts vs. FP32 attention reference):
  - Prefill relative L2 error: **`0.0043`** | Decode relative L2 error: **`0.0049`**
- **Calibrated p99.99 Static Scales** (`models/muse-glimmer-1.5/int8_kv_scales.json`, 13 Global NoPE layers):

| Global Layer | `k_scale` | `k_p99.99_absmax` | `v_scale` | `v_p99.99_absmax` |
|---:|---:|---:|---:|---:|
| Layer 3 | `0.032234` | `4.094` | `0.084154` | `10.688` |
| Layer 7 | `0.043623` | `5.540` | `0.060443` | `7.676` |
| Layer 11 | `0.031742` | `4.031` | `0.033623` | `4.270` |
| Layer 15 | `0.037156` | `4.719` | `0.053150` | `6.750` |
| Layer 19 | `0.039862` | `5.063` | `0.029114` | `3.698` |
| Layer 23 | `0.050109` | `6.364` | `0.042323` | `5.375` |
| Layer 27 | `0.051743` | `6.571` | `0.042323` | `5.375` |
| Layer 31 | `0.050443` | `6.406` | `0.035345` | `4.489` |
| Layer 35 | `0.041339` | `5.250` | `0.031988` | `4.063` |
| Layer 39 | `0.038948` | `4.946` | `0.044449` | `5.645` |
| Layer 43 | `0.045011` | `5.716` | `0.085630` | `10.875` |
| Layer 47 | `0.029159` | `3.703` | `0.090551` | `11.500` |
| Layer 51 | `0.028420` | `3.609` | `0.053308` | `6.770` |

---

## 7. Lossless Quality, Long-Context Needle & Parity Verification

Verified live on TPU v6e-1 (`temperature = 0`, zero restarts):

| Check | Result | Notes |
|---|---|---|
| `spec_k=0` vs `spec_k=8` greedy parity | **EXACT MATCH (100%)** | Bit-for-bit identical output text |
| `spec_k=0` vs `spec_k=15` (DFlash2) greedy parity | **EXACT MATCH (100%)** | Bit-for-bit identical output text (`300.1 tok/s` on 128 tok) |
| **12,726-token Needle-in-Haystack (`M >= 4096` MXU prefill + `int8_swa_bf16`)** | **EXACT PASS** | Exact retrieval of hidden code `AURORA-7492-TRILLIUM` |
| Standalone W4A8/W4A16 kernel accuracy (16 TPU shapes incl. real Layer-0 weights) | **PASS** | `cos = 0.999993–0.999998` decode, `0.99993–0.99995` MXU prefill |
| Offline syntax + XOR-0x88 + W4A8 algebra + Tree-DFlash2 (`test_offline_suite.py`) | **28 / 28 PASS** | `max_err = 1.21e-13` (FP64 machine epsilon) |
| Structured JSON & Factual Reasoning | **PASS** | `{"capital_of_france": "Paris", "primes_under_10": [2, 3, 5, 7], "sum_1_to_100": 5050}` |
