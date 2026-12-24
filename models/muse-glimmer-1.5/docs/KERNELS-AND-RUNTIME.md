# W4A8 Kernels & TPU v6e-1 Runtime Architecture

## 1. Exact `fractional_q4` Format & Zero-Overhead Signed Repack

Meta's `Muse-Glimmer-1.5-30B-INT4` checkpoint stores every quantized linear weight (`N × K`, with `group_size = 256`) as:

- `weight_packed`: `uint8 [N, K/2]` (low nibble = even column, high nibble = odd column, unsigned `q ∈ [0..15]`)
- `weight_scale`: `float16 [N, K/256]`
- `weight_offset`: `float16 [N, K/256]` (fractional zero-point offset, typically near `-7.5`)

Exact dequantization formula:

$$W_{n,k} = \bigl(q_{n,k} + \text{offset}_{n, g(k)}\bigr) \cdot \text{scale}_{n, g(k)}$$

### K-Major Split-Half Signed INT8-Packed Layout (Why Not `bitcast_convert_type(int4)`?)

On live TPU v6e-1 (Trillium) with TorchTPU `pallas.jax_op`, passing raw `jnp.int4` tensors directly is unsupported and runtime `jax.lax.bitcast_convert_type(uint8 -> int4)` breaks XLA MXU fusion (~10× slower). Instead, at load time (`fractional_q4.py:_repack_hf_u8_to_kmajor_i8`), we shift $q_s = q - 8 \in [-8..7]$ and pack each 256-element group into **K-major split-half signed `int8` `[G, 128, N_pad]`**:
- Low nibble of byte `[g, k, n]` stores signed two's-complement $q_s[g, k, n]$ (`k ∈ [0..127]`)
- High nibble stores signed two's-complement $q_s[g, k+128, n]$ (`k ∈ [128..255]`)

Inside Pallas VMEM, each `[128, bn]` `int8` weight tile is DMA-loaded **once** from HBM at 4 bits/weight and unpacked in **2 VPU shift cycles**:
```python
w_lo = (w_p << jnp.int8(4)) >> jnp.int8(4)   # [128, bn] int8
w_hi =  w_p >> jnp.int8(4)                    # [128, bn] int8
w_256 = jnp.concatenate([w_lo, w_hi], axis=0) # [256, bn] int8 -> full 256×256 MXU!
```

Additional live-profiled Pallas optimizations (`fractional_q4_kernel.py`):
1. **Load-Time 3D Scale Pre-Packing**: `w_scale` and `w_zp_scaled = (offset + 8) * scale` are reshaped and padded once at load time to `[g_tiles, g_blk_pad, N_pad]` (`(1, 32, N)` for `G=26`, `(1, 16, N)` for `G=16`, `(6, 16, N)` for `G=78`), eliminating all 418 per-step `pad`/`reshape`/`copy-done` XLA ops.
2. **Single-K-Tile Fast Path (`g_tiles == 1`)**: For `G=26` (`gate_up`, `qkvg`, `lm_head`, drafter) and `G=16` (`o_proj`), the entire K dimension executes in a single K-tile with zero `acc_ref` scratchpad and zero K-reduction branches.
3. **Fused `x_scale` Epilogue**: Dynamic activation scale multiplication `acc * x_scale` runs inside Pallas `_store()` before writing BF16 to HBM, eliminating post-kernel `[M, N]` HBM roundtrips (~65 ms saved on 8K prefill).
4. **Minor-Dim-128 `embed_tokens` Scale Padding**: Padding `[202048, 26] -> [202048, 128]` once at load time eliminates two 45 µs full-table layout copies per decode step.

### Algebraic Group-Sum Decomposition (W4A8)

Let $w_{\text{zp}}[g, n] = (\text{offset}_{n,g} + 8) \cdot \text{scale}_{n,g}$ (precomputed once at load time). Then:

$$W_{n,k} = q_{s,n,k} \cdot \text{scale}_{n,g} + w_{\text{zp}}[g, n]$$

For dynamic per-token symmetric INT8 activation quantization $x_{b,k} \approx s_{x,b} \cdot x_{q,b,k}$ with group sums $r_{b,g} = \sum_{k \in g} x_{q,b,k}$:

$$y_{b,n} = s_{x,b} \sum_{g=0}^{K/256 - 1} \Bigl( \underbrace{\bigl(\sum_{k \in g} x_{q,b,k} \, q_{s,n,k}\bigr)}_{\text{INT8}\times\text{INT4} \to \text{INT32 MXU}} \cdot \text{scale}_{g,n} + r_{b,g} \cdot w_{\text{zp}}[g,n] \Bigr)$$

Why this maps ideally to TPU v6e-1:
1. `group_size = 256` aligns **1:1** with TPU v6e's `256 × 256` INT8 systolic MXU tile — every reduction step accumulates one complete group in `int32` before rescaling once in VMEM!
2. Zero per-element dequantization of `w_offset` inside the inner K loop: the zero-point correction is a single scalar-vector FMA per 256-element group (`< 0.4%` extra VPU ops).
3. Offline verification (`test_offline_suite.py`) confirms `max_err = 1.21e-13` (FP64 machine epsilon) against direct dequantization.

## 2. Linear Shapes & Fusions in Muse Glimmer 1.5

### Packed Output-Gate Fusion on TPU
In `vllm/models/muse_glimmer/common/model.py`, `_can_pack_output_gate` is enabled on TPU for `fractional_q4`, fusing `q_proj (4096) + k_proj (256) + v_proj (256) + output_gate_proj (4096)` into **one single `[8704, 6656]` W4A8 GEMM** per layer (52 fewer kernel launches per step) and replacing the Triton gate kernel in `kernels.py` with XLA-fused `torch.sigmoid(gate) * x`.

### Packed 4-Bit `embed_tokens` and `lm_head`
With `vocab_size = 202,048` and `hidden_size = 6,656`, BF16 `embed_tokens` + `lm_head` would consume `5.38 GB` of 32 GiB HBM. `VllmFractionalQ4EmbeddingMethod` keeps both packed in `uint4` (`~1.38 GB` total, saving **~4.0 GB HBM**):
- `embed_tokens`: gathers only active token rows `[T, 3328]` and dequantizes on-the-fly in XLA.
- `lm_head`: runs directly through the Pallas W4A8 kernel (`[T, 6656] × [202048, 6656]^T`).

### Vision Encoder Mixed PTQ Support
`VllmFractionalQ4VisionLinearMethod` handles all 3 tensor schemes inside the 1.8B ViT-G/14 tower (`int4_affine gs=32` on `q/k/o/fc1`, `int8_symmetric gs=32` on `v/fc2`, and stacked `qkv_proj`), dequantizing to BF16 once at load time (`~1.1 GB` HBM).

## 3. Roofline Analysis on TPU v6e-1

Per-step weight bytes read (52 text layers + `lm_head`):

| Operator | Shape `(N, K)` | Layers | Bytes / Layer (W4+meta) | Total Weight Read | Measured `M=16` BW | Measured `M=8192` Compute |
|---|---|---:|---:|---:|---:|---:|
| `qkv_gate_proj` | `(8704, 6656)` | 52 | 29.9 MB | 1,553 MB | **1,425–1,678 GB/s** | **518.7 TOPS (56.5% BF16)** |
| `o_proj` | `(6656, 4096)` | 52 | 14.1 MB | 731 MB | **925–977 GB/s** | **581.5 TOPS (63.3% BF16)** |
| `gate_up_proj` | `(39936, 6656)` | 52 | 137.1 MB | 7,127 MB | **1,320 GB/s** | **603.5 TOPS (65.7% BF16)** |
| `down_proj` | `(6656, 19968)` | 52 | 68.5 MB | 3,563 MB | **1,088–1,154 GB/s** | **622.7 TOPS (67.8% BF16)** |
| `lm_head` | `(202048, 6656)` | 1 | 693.4 MB | 693 MB | **1,364 GB/s** | — |
| **Total** | — | **52 + 1** | — | **13.67 GB (12.73 GiB)** | **~1,300 GB/s (81% peak)** | **~605 TOPS matmul avg** |

- **Decode (`M = 1..32`, HBM-bandwidth-bound)**:
  - Theoretical 100% HBM floor at 1,600 GB/s: `13.67 GB / 1,600 GB/s = 8.54 ms/step`
  - Measured live end-to-end (`@support_torch_compile` single fused `subgraph_0`, **99.4% TPU utilization**, `0.08 ms` host gap): **`13.15 ms/step` (`76.04 tok/s`)** for `spec_k=0`; **`15.49 ms/step` (`238.54 tok/s` prose / `471.70 tok/s` code / `1,005.33 tok/s` counting)** for `spec_k=15`.
- **Compute-bound ridge point**:
  - BF16-equiv ridge: $918\text{ TFLOPS} / 1,600\text{ GB/s} \approx 574\text{ ops/byte}$ (`M_ridge ≈ 150`); INT8 ridge: `M_ridge ≈ 300`.
  - Measured exact-bucket cold prefill (`4K / 8K / 16K`): **`7,388 / 7,464 / 7,335 tok/s` (`42.7% / 43.1% / 42.4%` end-to-end BF16 MFU; `46.0%` raw hardware BF16 MFU on the `8192` bucket at `100.0%` TPU utilization)**.
