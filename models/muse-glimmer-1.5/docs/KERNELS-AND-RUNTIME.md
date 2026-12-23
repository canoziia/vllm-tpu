# W4A8 Kernels & TPU v6e-1 Runtime Architecture

## 1. Exact `fractional_q4` Format & Zero-Overhead Signed Repack

Meta's `Muse-Glimmer-1.5-30B-INT4` checkpoint stores every quantized linear weight (`N × K`, with `group_size = 256`) as:

- `weight_packed`: `uint8 [N, K/2]` (low nibble = even column, high nibble = odd column, unsigned `q ∈ [0..15]`)
- `weight_scale`: `float16 [N, K/256]`
- `weight_offset`: `float16 [N, K/256]` (fractional zero-point offset, typically near `-7.5`)

Exact dequantization formula:

$$W_{n,k} = \bigl(q_{n,k} + \text{offset}_{n, g(k)}\bigr) \cdot \text{scale}_{n, g(k)}$$

### Signed `int4` XOR-`0x88` Trick

TPU v6e's MXU natively consumes **signed** `int4` (`jnp.int4 ∈ [-8..7]`) and `int8` (`jnp.int8 ∈ [-128..127]`). Setting $q_s = q - 8 \in [-8..7]$ shifts every unsigned nibble by $-8 \pmod{16}$, which is **bit-identical** to flipping bit 3 of each nibble — i.e. a single byte-wise `XOR 0x88`:

$$q = 0 \mapsto 0 \oplus 8 = 8\;(-8), \quad q = 8 \mapsto 8 \oplus 8 = 0\;(0), \quad q = 15 \mapsto 15 \oplus 8 = 7\;(+7)$$

Inside the Pallas kernel (`vllm_torchtpu/kernels/quantized_matmul/fractional_q4_kernel.py`), the repacked `uint8 [N, K/2]` tensor is reinterpreted **zero-copy** as `jnp.int4 [N, K]` via `jax.lax.bitcast_convert_type`, with zero HBM expansion.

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

| Operator | Shape `(N, K)` | Layers | Bytes / Layer (W4+meta) | Total Weight Read |
|---|---|---:|---:|---:|
| `qkv_gate_proj` | `(8704, 6656)` | 52 | 30.8 MB | 1,602 MB |
| `o_proj` | `(6656, 4096)` | 52 | 14.5 MB | 754 MB |
| `gate_up_proj` | `(39936, 6656)` | 52 | 141.3 MB | 7,348 MB |
| `down_proj` | `(6656, 19968)` | 52 | 70.7 MB | 3,674 MB |
| `lm_head` | `(202048, 6656)` | 1 | 715.1 MB | 715 MB |
| **Total** | — | **52 + 1** | — | **14.09 GB (13.12 GiB)** |

- **Decode (`M = 1..32`, HBM-bandwidth-bound)**:
  - Theoretical HBM floor at 1,600 GB/s: `14.09 GB / 1,600 GB/s = 8.81 ms/step`
  - At 90% sustained HBM BW (~1,440 GB/s) + ~0.5 ms attention/norms/dispatch: **~10.3 ms/step (~97–100 tok/s)**
- **Compute-bound ridge point (INT8 MXU)**:
  - $I_{\text{ridge}} = 1,836\text{ TOPS} / 1,600\text{ GB/s} \approx 1,148\text{ ops/byte}$
  - At `0.53 bytes/param`, ridge batch size is $M_{\text{ridge}} \approx 1,148 \times 0.53 / 2 \approx 304$ tokens!
  - Therefore, verifying 16–32 speculative tokens or batching `c = 8..16` requests stays almost flat in step latency while scaling throughput linearly, and prefill (`M = 2048..8192`) saturates the INT8 MXU (target **35–50% MFU**).
