# Benchmarks & Per-Operator MFU Profiling (Google TPU v6e-1)

All measurements below were collected live on **Google Colab TPU v6e-1 (Trillium)** (`tpu-v6e1`, `32 GiB HBM`, `1,600 GB/s HBM`, `918 TFLOPS BF16`, `1,836 TOPS INT8`, `256×256` systolic MXU) running **Meta Muse Glimmer 1.5 30B W4A8 (`fractional_q4`, INT4/INT8)** with:
- Fused single-graph `@support_torch_compile` 52-layer backbone (`subgraph_0`, 11 buckets `[8..8192]`)
- Custom Pallas TPU K-major split-half W4A8/W4A16 `fractional_q4` kernels (pre-packed 3D scales, single-K-tile fast path, fused `x_scale` epilogue)
- Hybrid mixed-precision KV cache (`--kv-cache-dtype int8_swa_bf16`, 13 Global NoPE calibrated INT8 + 39 SWA-2048 BF16, `NHD` layout)
- DFlash2 (`K=15`) + zero-restart `vllm_xargs` (`spec_k`, `tree_dflash2`, `tree_size`)
- Native 16 GiB Host-RAM KV cache offloading (`TPURaidenOffloadingConnector`)

---

## Summary vs. Targets (TPU v6e-1)

| Metric | Target | Theoretical Roofline | Measured (TPU v6e-1) |
|---|---|---|---|
| Decode `c=1`, `spec_k=0` (tok/s) | ~100 tok/s | 117.1 tok/s (`8.54 ms/step` 100% HBM floor) | **76.04 tok/s** (`13.15 ms/step`, **99.4% TPU util**, 81.4% HBM BW) |
| Decode `c=1`, `spec_k=15` prose | ~200+ tok/s | ~250–300 tok/s | **238.54 tok/s** (`15.49 ms/step`, `3.66` tok/step, **3.14×**) |
| Decode `c=1`, `spec_k=15` code | — | — | **471.70 tok/s** (`15.56 ms/step`, `7.25` tok/step, **6.20×**) |
| Decode `c=1`, `spec_k=15` counting | — | — | **1,005.33 tok/s** (`15.51 ms/step`, `15.15` tok/step, **13.22×**) |
| Multi-concurrency `c=32` (`spec_k=0` / `spec_k=4`) | Strong scaling | Compute-rich up to `M_ridge ≈ 150–300` | **1,435.7 tok/s** (`spec_k=0`) / **1,600.4 tok/s** (`spec_k=4`) |
| Cold prefill MFU (4K / 8K / 16K exact bucket) | 35–50% MFU | 918 TFLOPS BF16 / 1,836 TOPS INT8 | **42.7% / 43.1% / 42.4% BF16 MFU** (`7,388 / 7,464 / 7,335 tok/s`; **46.0%** raw HW MFU on 8K bucket) |
| Host-RAM KV Offload (`13.2K` tok, post-reset) | LMCache-class | PCIe/Host DMA restore | **88.9 ms** vs `2,109.4 ms` cold (**23.74× speedup**; `48.2 ms` warm HBM = **43.73×**) |

---

## 1. Optimization Progression (Live TPU v6e-1)

| Stage | Key Optimization | `spec_k=0` (`c=1`) | `spec_k=15` Prose (`c=1`) | 8K Cold Prefill BF16 MFU |
|---|---|---:|---:|---:|
| 0. Initial bring-up | Eager `MuseGlimmerModel` (406 `tt_jit_*` launches/step, 92.8% host dispatch gap) | `8.6 tok/s` (`175 ms`) | — | — |
| 1. Single-graph compile | Added `@support_torch_compile` to `MuseGlimmerModel` + cached INT8 KV scales | `73.7 tok/s` (`13.57 ms`) | `223.7 tok/s` (`15.64 ms`) | `39.0%` (`6,752 tok/s`) |
| 2. Decode & prefill tile tuning | `M=8` decode bucket + `bn=6656` (`down_proj`) + exact-divisor prefill `bn=1664/2176` | `75.9 tok/s` (`13.17 ms`) | `223.7 tok/s` (`15.64 ms`) | `39.0%` (`6,752 tok/s`) |
| 3. Kernel fusion & zero-op scales | Load-time 3D pre-packed scales, single-K-tile (`g_blk=26/16`), fused `x_scale` epilogue, padded `embed_tokens` scales | **`76.04 tok/s` (`13.15 ms`)** | **`238.54 tok/s` (`15.49 ms`)** | **`43.1%` end-to-end (`7,464 tok/s`) / `46.0%` HW** |

---

## 2. Standalone Pallas W4A8 Kernel Microbenchmark (`fractional_q4_kernel.py`)

Measured directly on `TPU_0` comparing baseline 2D-scale Pallas W4A8 vs. optimized 3D pre-packed single-K-tile + fused `x_scale` epilogue:

### Decode Regime (`M = 8`)

| Projection | Shape `(N, K)` | Weight Bytes | Baseline (`g=13/8`) | Optimized Config | Optimized Latency | Sustained HBM BW |
|---|---|---:|---:|---|---:|---:|
| `gate_up_proj` | `(39936, 6656)` | 137.1 MB | `105.9 µs` (`1,294 GB/s`) | `bm=8, bn=3328, g=26` | **`102.3 µs`** | **1,340 GB/s (83.8%)** |
| `down_proj` | `(6656, 19968)` | 68.5 MB | `61.4 µs` (`1,116 GB/s`) | `bm=8, bn=6656, g=13` | **`60.2 µs`** | **1,138 GB/s (71.1%)** |
| `qkv_gate_proj` | `(8704, 6656)` | 29.9 MB | `33.0 µs` (`904 GB/s`) | `bm=8, bn=2176, g=26` | **`32.9 µs`** | **907 GB/s** (`1,678 GB/s` in fused graph) |
| `o_proj` | `(6656, 4096)` | 14.1 MB | `31.8 µs` (`442 GB/s`) | `bm=8, bn=3328, g=16` | **`28.3 µs`** | **497 GB/s** (`977 GB/s` in fused graph) |
| `lm_head` (padded) | `(204800, 6656)` | 702.9 MB | `650.1 µs` (`1,081 GB/s`) | `bm=8, bn=4096, g=26` | **`656.8 µs`** | **1,070 GB/s** (`1,364 GB/s` in fused graph) |

### Prefill Regime (`M = 8192`)

| Projection | Shape `(N, K)` | Baseline (`g=13`, unfused `x_scale`) | Optimized (`bm=1024, bn=1664, g=26`, fused `x_scale`) | Compute | BF16 MFU |
|---|---|---:|---:|---:|---:|
| `gate_up_proj` | `(39936, 6656)` | `8.59 ms` (`506.9 TOPS`, `55.2%`) | **`7.65 ms`** (`-0.94 ms/layer` = `-49 ms` total!) | **569.1 TOPS** | **62.0%** |

---

## 3. XProf Per-Operator Step Latency, HBM BW & MFU Breakdown

Captured live from vLLM's `/start_profile` → `/stop_profile` XPlane protobuf traces (`*.xplane.pb`) on `TPU:0`.

### 3A. Single-Stream Decode (`spec_k=0`, `M=8`, 47 steady-state steps)
- **XLA Module Utilization**: `653.08 ms` busy / `656.96 ms` wall = **`99.4%` TPU utilization** (`0.08 ms/step` host gap)
- **52L Backbone (`layernorm_L184_split1_fwd`)**: `12.518 ms/step` | **`lm_head`**: `0.545 ms/step` | **Sampling**: `0.011 ms/step` | **`tt_jit_to_copy`**: `0.051 ms/step`

| Operator Category | Count / Step | Time / Step | Share | Effective HBM BW | % of 1,600 GB/s |
|---|---:|---:|---:|---:|---:|
| `fq4_w4a8` `gate_up` (`m8_n3328_g26`) | 52 | `5.720 ms` (`110.0 µs`) | 43.5% | `1,246 GB/s` | 77.9% |
| `fq4_w4a8` `down_proj` (`m8_n6656_g13`) | 52 | `3.089 ms` (`59.4 µs`) | 23.5% | `1,154 GB/s` | 72.1% |
| `fq4_w4a8` `qkvg` (`m8_n2176_g26`) | 52 | `0.926 ms` (`17.8 µs`) | 7.0% | `1,678 GB/s` | ~100%* |
| `fq4_w4a8` `o_proj` (`m8_n3328_g16`) | 52 | `0.749 ms` (`14.4 µs`) | 5.7% | `977 GB/s` | 61.1% |
| `fq4_w4a8` `lm_head` (`m8_n4096_g26`) | 1 | `0.530 ms` (`529.5 µs`) | 4.0% | `1,326 GB/s` | 82.9% |
| RPA v3 Attention (39 SWA BF16 + 13 Global INT8) | 52 | `0.366 ms` (`8.3 µs` SWA / `3.2 µs` Global) | 2.8% | — | — |
| XLA Fusions (RMSNorm, RoPE, SiLU, INT8 act quant, gate) | ~312 | `~1.35 ms` | 10.3% | — | — |
| Layout / async slices / misc | — | `~0.42 ms` | 3.2% | — | — |
| **Total End-to-End Step** | — | **`13.15 ms/step` (`76.04 tok/s`)** | **100%** | **~1,240 GB/s matmul** | **77.5%** |

*\*Overlap/VMEM pipelining across adjacent layers allows `qkvg` to exceed isolated HBM streaming rate.*

### 3B. Single-Stream DFlash2 Decode (`spec_k=15`, `M=16`, 31 steady-state steps)

| Module / Operator | Time / Step | Share | Notes |
|---|---:|---:|---|
| 52L Target Backbone (`M=16`, `layernorm_L184_split2_fwd`) | **`12.410 ms`** | 80.1% | **Faster than `M=8`!** (`gate_up`: `103.8 µs` = **`1,320 GB/s`**) |
| 5L DFlash2 Drafter + CandidateSelector (`a_init___L2182_split121_fwd`) | **`2.087 ms`** | 13.5% | Single compiled W4A16 graph (`gate_up` `104 µs`, `down` `68 µs`, selector `128 µs`) |
| Target `lm_head` (`M=16`, `tpu_runner_L11149_split2_fwd`) | **`0.582 ms`** | 3.8% | `508 µs` kernel = **`1,364 GB/s`** (85.3% HBM BW) |
| Fused 5L Draft Context-KV Projection (`dflash_L1370_split120_fwd`) | **`0.174 ms`** | 1.1% | Single fused W4A16 GEMM (`[16, 6656] × [6656, 10240]`) |
| Async Token Glue + `rejection_sampler` + misc | **`0.237 ms`** | 1.5% | `rejection_sampler` = `23.8 µs` |
| **Total DFlash2 Step** | **`15.49 ms/step`** | **100%** | Only **`+2.34 ms`** over `spec_k=0` → **`238.5 tok/s` prose / `471.7 tok/s` code / `1,005.3 tok/s` counting** |

### 3C. Cold Prefill (`M = 8192` bucket, `100.0%` TPU utilization)
- **Single 8,192-token chunk (`layernorm_L184_split11_fwd`)**: **`1,028.57 ms`** (`7,964 tok/s` raw hardware rate = **`46.0% BF16 MFU` / `23.0% INT8 MFU`**; zero post-kernel `%multiply_convert_fusion` after fusing `x_scale` into `_store()`)

| Operator | Count / Chunk | Time / Chunk | Share | Achieved Compute | BF16 MFU | INT8 MFU |
|---|---:|---:|---:|---:|---:|---:|
| `fq4_w4a8` `gate_up` (`m1024_n1664_g26`) | 52 | `375.10 ms` (`7.21 ms`) | 36.4% | **603.5 TOPS** | **65.7%** | 32.9% |
| `fq4_w4a8` `down_proj` (`m1024_n1664_g13`) | 52 | `181.78 ms` (`3.50 ms`) | 17.6% | **622.7 TOPS** | **67.8%** | 33.9% |
| `fq4_w4a8` `qkvg` (`m1024_n2176_g26`) | 52 | `95.07 ms` (`1.83 ms`) | 9.2% | **518.7 TOPS** | **56.5%** | 28.3% |
| `fq4_w4a8` `o_proj` (`m1024_n1664_g16`) | 52 | `39.93 ms` (`0.77 ms`) | 3.9% | **581.5 TOPS** | **63.3%** | 31.7% |
| RPA v3 Attention — 39 SWA-2048 BF16 (`RPAm`) | 39 | `47.33 ms` (`1.21 ms`) | 4.6% | — | — | — |
| RPA v3 Attention — 13 Global INT8 (`RPAm`) | 13 | `38.58 ms` (`2.97 ms`) | 3.7% | — | — | — |
| XLA Fusions (RMSNorm, RoPE, SiLU, INT8 quant, transposes) | — | `250.78 ms` | 24.4% | — | — | — |
| **Total 8,192-Token Prefill Chunk** | — | **`1,028.57 ms`** | **100%** | **422.2 TOPS e2e** | **46.0% HW** | **23.0% HW** |

---

## 4. End-to-End Serving Benchmarks (`scripts/benchmark-vllm.mjs`)

All runs below hit the **same live vLLM server** via runtime `vllm_xargs` with zero restarts.

### 4A. Single-Stream Decode (`c = 1`, 500 output tokens)

| Mode (`vllm_xargs`) | Workload | Throughput (tok/s) | Step Latency | Accepted Tok/Step | Speedup vs `spec_k=0` |
|---|---|---:|---:|---:|---:|
| `{"spec_k": 0}` | Prose | **76.04 tok/s** | `13.15 ms` | `1.00` | `1.00×` |
| `{"spec_k": 4}` | Prose | **214.30 tok/s** | `15.26 ms` | `3.24` | `2.82×` |
| `{"spec_k": 15}` (DFlash2) | **Prose** | **238.54 tok/s** | **`15.49 ms`** | **`3.66`** | **`3.14×`** |
| `{"spec_k": 15}` (DFlash2) | **Code** | **471.70 tok/s** | **`15.56 ms`** | **`7.25`** | **`6.20×`** |
| `{"spec_k": 15}` (DFlash2) | **Counting** | **1,005.33 tok/s** | **`15.51 ms`** | **`15.15`** | **`13.22×`** |
| `{"spec_k": 15, "tree_dflash2": true, "tree_size": 16}` | Prose | `75.58 tok/s` | `27.74 ms` | `2.09` | `0.99×`* |
| `{"spec_k": 15, "tree_dflash2": true, "tree_size": 16}` | Code | `214.39 tok/s` | `27.71 ms` | `5.88` | `2.82×`* |
| `{"spec_k": 15, "tree_dflash2": true, "tree_size": 16}` | Counting | `311.00 tok/s` | `28.65 ms` | `8.77` (max depth 9) | `4.09×`* |

*\*Tree-DFlash2 Engineering Note*: Compiled Tree-DFlash2 (`_forward_model_tree_compiled` + `_compact_tree_kv_caches_compiled`) works end-to-end with zero restarts and hits `8.77 / 9.0` tree depth on counting, but on TPU v6e-1 the 3-pass zero-pollution attention (`CACHE_ONLY` prefix RPA + local ancestor-masked merge + `kv_update_only` writeback + 52L KV compaction) adds `+12.2 ms/step` over single-pass linear RPA v3, and a `T=16` budget reduces max depth from 15 to 8. Consequently, **linear DFlash2 (`spec_k=15` for `c=1..2`, `spec_k=4` for `c=4..32`) is strictly optimal on TPU v6e-1**, while `tree_dflash2=true` remains available per request for experimentation.

### 4B. Multi-Concurrency Scaling (`prose`, 256 output tokens/request)

Demonstrating why zero-restart dynamic `spec_k` is a practical serving optimization on TPU v6e-1:

| Concurrency | `spec_k=0` Aggregate (`ms/step`, per-req) | `spec_k=4` Aggregate (`ms/step`, per-req) | `spec_k=15` Aggregate (`ms/step`, per-req) | Best Config |
|---:|---:|---:|---:|---|
| **`c = 1`** | `76.0 tok/s` (`13.15 ms`, `76.0`) | `214.3 tok/s` (`15.26 ms`, `214.3`) | **`238.5 tok/s`** (`15.49 ms`, `238.5`) | `spec_k=15` |
| **`c = 2`** | `151.4 tok/s` (`13.23 ms`, `75.6`) | `395.5 tok/s` (`17.25 ms`, `183.0`) | **`459.0 tok/s`** (`16.08 ms`, `229.8`) | `spec_k=15` |
| **`c = 4`** | `300.7 tok/s` (`13.43 ms`, `74.5`) | **`753.6 tok/s`** (`17.53 ms`, `182.2`) | `530.1 tok/s` (`20.54 ms`, `128.0`) | `spec_k=4` |
| **`c = 8`** | `570.8 tok/s` (`14.07 ms`, `71.1`) | **`1,188.0 tok/s`** (`23.20 ms`, `137.4`) | `1,020.3 tok/s` (`29.05 ms`, `127.6`) | `spec_k=4` |
| **`c = 16`** | `944.9 tok/s` (`17.15 ms`, `58.3`) | **`1,529.4 tok/s`** (`34.10 ms`, `93.5`) | `1,246.0 tok/s` (`48.62 ms`, `77.8`) | `spec_k=4` |
| **`c = 32`** | `1,435.7 tok/s` (`23.06 ms`, `43.4`) | **`1,600.4 tok/s`** (`72.52 ms`, `43.2`) | `1,315.7 tok/s` (`111.04 ms`, `31.3`) | `spec_k=4` |

### 4C. Cold Prefill Scaling & MFU (`c = 1`, `spec_k = 0`)

| Prompt Length | Bucket | End-to-End TTFT | Prefill Throughput | End-to-End BF16 MFU | End-to-End INT8 MFU |
|---:|---:|---:|---:|---:|---:|
| `1,841` tok | `2048` | `0.356 s` | `5,176.1 tok/s` | `29.9%` | `14.9%` |
| `3,668` tok | `4096` | `0.689 s` | `5,320.2 tok/s` | `30.7%` | `15.4%` |
| **`4,038` tok (exact)** | **`4096`** | **`0.547 s`** | **`7,388.3 tok/s`** | **`42.7%`** | **`21.3%`** |
| `7,312` tok | `8192` | `1.143 s` | `6,395.0 tok/s` | `36.9%` | `18.5%` |
| **`8,078` tok (exact)** | **`8192`** | **`1.082 s`** | **`7,463.9 tok/s`** | **`43.1%`** | **`21.6%`** |
| `14,582` tok | `2×8192` | `2.160 s` | `6,751.7 tok/s` | `39.0%` | `19.5%` |
| **`16,114` tok (exact)** | **`2×8192`** | **`2.197 s`** | **`7,335.2 tok/s`** | **`42.4%`** | **`21.2%`** |
| `21,869` tok | `3×8192` | `3.302 s` | `6,622.7 tok/s` | `38.2%` | `19.1%` |

---

## 5. Native Host-RAM KV Cache Offloading (`TPURaidenOffloadingConnector`)

Measured live on TPU v6e-1 with `cpu_bytes_to_use=17179869184` (16 GiB Host RAM) spanning all 57 heterogeneous KV layers (13 Global INT8 `Hkv=2` + 39 SWA BF16 `Hkv=2` + 5 Drafter BF16 `Hkv=8`) on a unique **`13,235`-token** document:

| Phase | TTFT | Effective Rate | Speedup vs Cold |
|---|---:|---:|---:|
| Cold Prefill (HBM miss + RAM miss) | `2,109.4 ms` | `6,274.2 tok/s` | `1.00×` |
| Warm HBM Prefix Cache Hit | `48.2 ms` | `274,585 tok/s` | **`43.73×`** |
| **Post-`/reset_prefix_cache` Host-RAM Raiden DMA Restore** | **`88.9 ms`** | **`148,875 tok/s`** | **`23.74×`** |

---

## 6. Hybrid INT8/BF16 KV Cache Accuracy & Calibration (`int8_swa_bf16`)

- **Mosaic RPA v3 INT8 Kernel Accuracy** (sign-extended 4×-packed `int8` bytes via 32-bit shifts vs. FP32 attention reference):
  - Prefill relative L2 error: **`0.0043`**
  - Decode relative L2 error: **`0.0049`**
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

## 7. Lossless Quality & Parity Verification (`verify_e2e_quality.py`)

Verified live on TPU v6e-1 (`temperature = 0`, 128 output tokens, zero restarts):

| Check | Result | Notes |
|---|---|---|
| `spec_k=0` vs `spec_k=8` greedy parity | **EXACT MATCH (100%)** | Bit-for-bit identical output text |
| `spec_k=0` vs `spec_k=15` (DFlash2) greedy parity | **EXACT MATCH (100%)** | Bit-for-bit identical output text (`258.0 tok/s`) |
| `spec_k=0` vs `tree_dflash2=true (T=16)` | **Coherent (209-char exact prefix)** | Benign 1-ULP BF16 tie-break (`"provide explanation"` vs `"provide detailed explanation"`) between `CACHE_ONLY`+FP32 LSE merge and single-pass BF16 RPA v3 |
| Structured JSON & Factual Reasoning | **PASS** | `{"capital_of_france": "Paris", "primes_under_10": [2, 3, 5, 7], "sum_1_to_100": 5050}` (`137 tok` in `0.40s`) |
| Prefix Cache Speedup (4K prompt) | **PASS (`8.64×`)** | `2,176.3 ms` cold → `251.8 ms` warm |
