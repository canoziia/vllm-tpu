# Benchmarks & Per-Operator MFU Profiling (TPU v6e-1)

> **Status**: Hardware measurement pending Colab TPU v6e-1 runtime allocation (Colab backend currently returning HTTP 503 on `POST /tun/m/assign` for `V6E1`). All tables below will be populated with measured TPU v6e-1 numbers, XProf per-op MFU breakdowns, and autotuned kernel configs as soon as `v6e-dev` is provisioned.

## Hardware Reference & Targets (Google TPU v6e-1)

- **Peak INT8 MXU**: `1,836 TOPS` (`256×256` systolic array)
- **Peak BF16 MXU**: `918 TFLOPS`
- **HBM2e**: `32 GiB`, `1,600 GB/s`

| Metric | Target | Theoretical Roofline | Measured (TPU v6e-1) |
|---|---|---|---|
| Decode `c=1`, `spec_k=0` (tok/s) | ~100 tok/s | 113.5 tok/s (`8.81 ms/step` weight floor) | _Pending live TPU run_ |
| Decode `c=1`, `spec_k=0` (ms/step) | ~10 ms/step | 8.81 ms/step | _Pending live TPU run_ |
| Decode `c=1`, DFlash2 / Tree-DFlash2 (prose tok/s) | ~200+ tok/s | ~250–350 tok/s (`τ ≈ 3–4`, `~11–12 ms/step`) | _Pending live TPU run_ |
| Multi-concurrency aggregate (`c=8 / 16 / 32`) | Strong scaling | Linear up to `M_ridge ≈ 304` | _Pending live TPU run_ |
| Cold prefill MFU (INT8 MXU) | 35–50% MFU | 1,836 TOPS peak | _Pending live TPU run_ |

## 1. Standalone Pallas W4A8 / W4A16 Kernel Microbenchmark

Command:
```bash
python3 models/muse-glimmer-1.5/scripts/bench_w4a8_kernel.py --mode both --autotune
```

_Results table to be populated from TPU v6e-1 run across shapes `(8704, 6656)`, `(6656, 4096)`, `(39936, 6656)`, `(6656, 19968)`, `(202048, 6656)` and batch sizes `M = 1, 16, 32, 64, 256, 1024, 4096`._

## 2. XProf Per-Operator Step Latency & MFU Breakdown

Command:
```bash
python3 scripts/profile-tpu-ops.py --trace-dir /tmp/tpu-xprof-decode
python3 scripts/profile-tpu-ops.py --trace-dir /tmp/tpu-xprof-prefill
```

_Per-operator breakdown (W4A8 QKV+Gate / O / GateUp / Down / LMHead, RPA v3 SWA BF16 & Global INT8 attention, RMSNorm/RoPE/Gate, DFlash2 drafter, host dispatch) to be populated from TPU v6e-1 XProf traces._

## 3. End-to-End Serving Benchmark Suite

Command:
```bash
bash scripts/run-standard-benchmark.sh
```

_Concurrency sweep (`c=1, 2, 4, 8, 16, 32`), `spec_k=0` vs `spec_k=15` vs `tree_dflash2=true`, cold vs warm Raiden Host-RAM KV offload TTFT, and INT8 KV parity results to be populated from live TPU v6e-1 run._
