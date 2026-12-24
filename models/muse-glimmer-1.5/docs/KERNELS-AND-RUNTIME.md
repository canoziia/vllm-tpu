# W4A8 Kernels & TPU v6e-1 Runtime Architecture

## 1. Exact `fractional_q4` Format & Interleaved Signed Repack

Meta's `Muse-Glimmer-1.5-30B-INT4` checkpoint stores every quantized linear weight (`N × K`, with `group_size = 256`) as:

- `weight_packed`: `uint8 [N, K/2]` (low nibble = even column, high nibble = odd column, unsigned `q ∈ [0..15]`)
- `weight_scale`: `float16 [N, K/256]`
- `weight_offset`: `float16 [N, K/256]` (fractional zero-point offset, typically near `-7.5`)

Exact dequantization formula:

$$W_{n,k} = \bigl(q_{n,k} + \text{offset}_{n, g(k)}\bigr) \cdot \text{scale}_{n, g(k)}$$

### K-Major Interleaved Signed INT8-Packed Layout (`XOR 0x88` + `pltpu.bitcast`)

At load time (`fractional_q4.py:_repack_hf_u8_to_kmajor_i8`), subtracting 8 from both unsigned 4-bit nibbles ($q_s = q - 8 \in [-8..7]$) is a single bytewise `XOR 0x88` (`torch.bitwise_xor(weight_packed, 0x88)`), followed by reshape and transpose to **K-major interleaved signed `int8` `[G, 128, N_pad]`**.

Inside Pallas TPU VMEM, each `[128, bn]` `int8` weight tile is DMA-loaded once from HBM at 4 bits/weight and unpacked in **one vector instruction** directly into `[256, bn]` `int8` (or `bfloat16` for W4A16 drafter linears):

```python
w_i8 = pltpu.bitcast(w_r[i, :, c0:c1], jnp.int4).astype(jnp.int8)  # [256, csz] int8 -> 256x256 MXU
```

### Dual Execution Paths (`fractional_q4_kernel.py`)

1. **Decode & Medium Batches (`M <= 2048` or `o_proj`) — Fused Pallas TPU W4A8**:
   - **In-kernel dynamic activation quantization**: runs inside Pallas VMEM at `n_i == 0` (`x_q`, `x_gsum`, `x_scale`), eliminating external XLA activation quantization and transpose roundtrips.
   - **MXU zero-point matmul**: computes the fractional zero-point correction `xgs @ wz` outside the K-group loop as a single `dot_general`.
   - **Load-time 3D scale pre-packing**: `w_scale` and `w_zp_scaled = (offset + 8) * scale` are pre-packed once at load time into `[g_tiles, g_blk_pad, N_pad]` (`(1, 32, N)` for `G=26`, `(1, 16, N)` for `G=16`, `(13, 8, N)` for `G=78`), eliminating per-step `pad`/`reshape`/`copy` XLA ops.
   - **Single-K-tile fast path (`g_tiles == 1`)**: for `G ∈ {16, 26}` (`gate_up`, `qkvg`, `o_proj`, `lm_head`, drafter), the entire K reduction executes with zero `acc_ref` scratchpad.
   - **Tight decode VMEM limit (`32–40 MiB`) & `bm >= 16`**: matches each tile's actual working set so XLA MSA keeps live activations and prefetch buffers pinned in the remaining VMEM, avoiding VMEM-to-HBM eviction traffic.
   - **Precision**: FP32 accumulation for `M <= 64` (`cos = 0.999993–0.999998`), BF16→FP32 accumulation for `64 < M <= 2048` (override via `VLLM_TPU_FQ4_FP32_ACC=1`).

2. **Large Compute-Bound Prefill (`M >= 4096` and `N*K >= 50M`: `gate_up`, `down_proj`, `qkvg`) — Pallas Per-Channel INT8 Unpack + Native XLA 1,836-TOPS INT8 MXU**:
   - At `M >= 4096`, per-group `int32 → bf16 * ws` VPU rescaling hits a ~1,000 TOPS VPU ceiling (~54% INT8 MFU).
   - `_pallas_unpack_perchannel_int8` unpacks each layer's 4-bit weights in VMEM and fuses group scales + fractional zero-points into a per-channel `[K, N] int8` matrix (`cos = 0.99993–0.99995` on real Muse Glimmer weights; `0.14–0.28 ms/layer`), feeding a single native XLA **1,836-TOPS INT8 MXU `dot_general`** with fused epilogue:
     - `gate_up`: **`1,330 TOPS` (72.4% INT8 MFU)**
     - `down_proj`: **`1,229 TOPS` (67.0% INT8 MFU)**
     - `qkvg`: **`1,386 TOPS` (75.5% INT8 MFU)**
   - Opt-out to exact per-group Pallas prefill via `VLLM_TPU_FQ4_EXACT_PREFILL=1`.

3. **Drafter W4A16 (`fractional_q4_matmul_w4a16`)**:
   - Shares the exact same K-major interleaved layout with `pltpu.bitcast(int4)->bf16`, in-kernel `x_gsum`, and MXU `xgs @ wz` (`cos = 0.9999947–0.9999949` across all 4 drafter shapes including `fc` and `fused_kv`).

### Algebraic Group-Sum Decomposition (W4A8)

Let $w_{\text{zp}}[g, n] = (\text{offset}_{n,g} + 8) \cdot \text{scale}_{n,g}$ (precomputed once at load time). Then:

$$W_{n,k} = q_{s,n,k} \cdot \text{scale}_{n,g} + w_{\text{zp}}[g, n]$$

For dynamic per-token symmetric INT8 activation quantization $x_{b,k} \approx s_{x,b} \cdot x_{q,b,k}$ with group sums $r_{b,g} = \sum_{k \in g} x_{q,b,k}$:

$$y_{b,n} = s_{x,b} \sum_{g=0}^{K/256 - 1} \Bigl( \underbrace{\bigl(\sum_{k \in g} x_{q,b,k} \, q_{s,n,k}\bigr)}_{\text{INT8}\times\text{INT4} \to \text{INT32 MXU}} \cdot \text{scale}_{g,n} + r_{b,g} \cdot w_{\text{zp}}[g,n] \Bigr)$$

`group_size = 256` maps 1:1 to TPU v6e's `256 × 256` INT8 systolic MXU tile, and offline FP64 verification (`test_offline_suite.py`) confirms `max_err = 1.21e-13`.

## 2. Linear Shapes, Fusions & Attention Tuning in Muse Glimmer 1.5

### Packed Output-Gate Fusion on TPU
In `vllm/models/muse_glimmer/common/model.py`, `_can_pack_output_gate` is enabled on TPU for `fractional_q4`, fusing `q_proj (4096) + k_proj (256) + v_proj (256) + output_gate_proj (4096)` into **one single `[8704, 6656]` W4A8 GEMM** per layer (52 fewer kernel launches per step) and replacing the Triton gate kernel in `kernels.py` with XLA-fused `torch.sigmoid(gate) * x`.

### Packed 4-Bit `embed_tokens` and `lm_head`
With `vocab_size = 202,048` and `hidden_size = 6,656`, BF16 `embed_tokens` + `lm_head` would consume `5.38 GB` of 32 GiB HBM. `VllmFractionalQ4EmbeddingMethod` keeps both packed in `uint4` (`~1.38 GB` total, saving **~4.0 GB HBM**):
- `embed_tokens`: pads `[202048, 26] -> [202048, 128]` scales once at load time, gathers only active token rows `[T, 3328]`, and dequantizes on-the-fly in XLA.
- `lm_head`: padded once at load to 4096-aligned `204,800` and runs directly through the Pallas W4A8 kernel.

### Decode SWA Attention Block Cap (`ragged_paged_attention/v3/kernel.py`)
In upstream TorchTPU RPA, the `min_bkv_sz_to_peak` heuristic sized BF16 SWA decode tiles to `bkv_sz = bkv_csz = 16,384` — wasting `8.11 ms/step` at `c=32` computing masked-out 16K-wide tiles across the 39 SWA-2048 layers. Capping TPU v5/v6 decode to `bkv_sz = bkv_csz = min(min_bkv_sz_to_peak, max_kv, 512)` cut 39-layer SWA attention **8.05×** at `c=32` (`8.11 ms → 1.01 ms`) and **3.0×** at `c=1` (`0.36 ms → 0.12 ms`), lifting `c=32` throughput from `1,553` to **`2,340 tok/s` (`92.1%` per-stream retention)** and `c=128` to **`6,335 tok/s`**.

### Vision Encoder Mixed PTQ Support
`VllmFractionalQ4VisionLinearMethod` handles all 3 tensor schemes inside the 1.8B ViT-G/14 tower (`int4_affine gs=32` on `q/k/o/fc1`, `int8_symmetric gs=32` on `v/fc2`, and stacked `qkv_proj`), dequantizing to BF16 once at load time (`~1.1 GB` HBM).

## 3. Hardware Roofline & Sustained Silicon Floor on TPU v6e-1

Per-step weight bytes read (52 text layers + `lm_head`):

| Operator | Shape `(N, K)` | Layers | Bytes / Layer (W4+meta) | Total Weight Read | 100% Peak Floor (`1,600 GB/s`) | Measured 24L Sustained Floor |
|---|---|---:|---:|---:|---:|---:|
| `qkv_gate_proj` | `(8704, 6656)` | 52 | 29.9 MB | 1,553 MB | `0.97 ms` | `~1.04 ms` |
| `o_proj` | `(6656, 4096)` | 52 | 14.1 MB | 731 MB | `0.46 ms` | `~0.82 ms` |
| `gate_up_proj` | `(39936, 6656)` | 52 | 137.1 MB | 7,127 MB | `4.45 ms` | `5.62 ms` (`108.1 µs`, `1,268 GB/s`) |
| `down_proj` | `(6656, 19968)` | 52 | 68.5 MB | 3,563 MB | `2.23 ms` | `2.75 ms` (`52.9 µs`, `1,295 GB/s`) |
| `lm_head` (padded) | `(204800, 6656)` | 1 | 702.9 MB | 703 MB | `0.44 ms` | `0.56 ms` (`1,265 GB/s`) |
| **Total Weights** | — | **52 + 1** | — | **13.67 GB (12.73 GiB)** | **`8.55 ms` (nominal)** | **`10.02 ms` pure zero-compute DMA** |

Measured live over 24 independent `gate_up` layers (**3.3 GB**, defeating all HBM3e row-buffer/cache reuse):
- **Pure zero-compute Pallas 3D DMA ceiling**: `97.4 µs` (**`1,364 GB/s`**, **85.2%** of nominal 1,600 GB/s → **`10.02 ms`** pure zero-compute DMA floor for 13.67 GB).
- **Raw Google XLA `dot_general(int8, int4)`** (zero scales, zero ZP, zero quant): `112.2 µs` (**`1,185 GB/s`**, **74.0%** → `11.53 ms` raw XLA matmul floor).
- **Fused Pallas W4A8 (`vmem=32 MiB`)**: `108.1 µs` (**`1,268 GB/s`**, **79.2%** on `gate_up`; **`1,295 GB/s`**, **81.0%** on `down_proj`) — faster than raw Google XLA `int8 × int4` despite including dynamic activation quantization, per-group scales, and fractional zero-points!
- **Compute-bound INT8 ridge point**: `1,836 TOPS / 1,600 GB/s = 1,148 ops/byte` (`M_ridge ≈ 296` at 4-bit weights). On `M = 4096..8192` prefill, our Pallas-unpack + native XLA INT8 MXU path achieves **`67.0%–75.5%` per-matmul INT8 MFU** and **`39.7%` (4K) / `37.3%` (8K) / `35.7%` (16K) end-to-end INT8 MFU**.
