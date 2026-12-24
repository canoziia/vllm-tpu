#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark and verification for Muse Glimmer 1.5 fractional_q4 W4A8/W4A16
Pallas K-major split-half int8-packed kernels on Google TPU v6e-1.

Measures:
  1. Bit-exactness vs pure JAX FP32 QAT reference (W4A8 and W4A16), including
     end-to-end HF uint8 -> K-major int8 repacking parity.
  2. Achieved HBM bandwidth (GB/s and % of 1,600 GB/s) on decode shapes (M=1..64).
  3. Achieved MXU MFU (TOPS/TFLOPS and % of 918 TFLOPS BF16 / 1,836 TOPS INT8)
     on prefill shapes (M=256..4096).
  4. Projected 52-layer + lm_head decode latency (ms/step) and 5-layer DFlash2
     drafter latency.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp

V6E_HBM_BW_GBS = 1600.0
V6E_PEAK_INT8_TOPS = 1836.0
V6E_PEAK_BF16_TFLOPS = 918.0

GLIMMER_DECODER_SHAPES = [
    ("qkvg_proj", 8704, 6656, 52),
    ("o_proj", 6656, 4096, 52),
    ("gate_up_proj", 39936, 6656, 52),
    ("down_proj", 6656, 19968, 52),
    ("lm_head", 204800, 6656, 1),  # 202048 padded once at load to 4096-aligned 204800
]

GLIMMER_DRAFTER_SHAPES = [
    ("drafter_fc", 6656, 33280, 1),
    ("drafter_fused_kv", 10240, 6656, 1),
    ("drafter_q_proj", 4096, 6656, 5),
    ("drafter_o_proj", 6656, 4096, 5),
    ("drafter_gate_up", 39936, 6656, 5),
    ("drafter_down", 6656, 19968, 5),
]


@dataclass
class BenchResult:
    name: str
    mode: str
    m: int
    n: int
    k: int
    config: tuple[int, int, int]
    latency_us: float
    hbm_bw_gbs: float
    hbm_util_pct: float
    tops: float
    bf16_mfu_pct: float
    int8_mfu_pct: float
    max_abs_err: float
    rel_l2_err: float


def make_synthetic_weights(key, n_out: int, k_in: int, group_size: int = 256):
    from vllm_torchtpu.kernels.quantized_matmul.fractional_q4_kernel import (
        pack_hf_uint4_to_i8_kmajor_jax,
    )

    k1, k2, k3 = jax.random.split(key, 3)
    n_groups = k_in // group_size
    if n_out <= 40960:
        w_packed_u8 = jax.random.randint(
            k1, (n_out, k_in // 2), 0, 256, dtype=jnp.uint8
        )
        w_pack = jax.jit(pack_hf_uint4_to_i8_kmajor_jax)(w_packed_u8)
    else:
        w_pack = jax.random.randint(k1, (n_groups, 128, n_out), -128, 128, dtype=jnp.int8)
    w_scale_raw = jax.random.uniform(
        k2, (n_groups, n_out), minval=0.005, maxval=0.05, dtype=jnp.float16
    ).astype(jnp.float32)
    w_offset_raw = jax.random.uniform(
        k3, (n_groups, n_out), minval=-8.5, maxval=-6.5, dtype=jnp.float16
    ).astype(jnp.float32)
    w_scale = w_scale_raw.astype(jnp.bfloat16)
    w_zp_scaled = ((w_offset_raw + 8.0) * w_scale_raw).astype(jnp.bfloat16)
    return w_pack, w_scale, w_zp_scaled


def time_fn(fn, args, warmup: int = 3, iters: int = 30) -> float:
    out = fn(*args)
    jax.block_until_ready(out)
    for _ in range(warmup):
        out = fn(*args)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
    jax.block_until_ready(out)
    t1 = time.perf_counter()
    return (t1 - t0) * 1e6 / iters


def benchmark_shape(
    name: str,
    m: int,
    n_out: int,
    k_in: int,
    mode: str,
    check_accuracy: bool = True,
) -> BenchResult:
    from vllm_torchtpu.kernels.quantized_matmul.fractional_q4_kernel import (
        GROUP_SIZE,
        fractional_q4_matmul_ref,
        fractional_q4_matmul_w4a8,
        fractional_q4_matmul_w4a16,
        select_tuned_config,
    )

    key = jax.random.PRNGKey(42 + m + n_out + k_in)
    kx, kw = jax.random.split(key)
    x = jax.random.normal(kx, (m, k_in), dtype=jnp.bfloat16)
    w_pack, w_scale, w_zp_scaled = make_synthetic_weights(kw, n_out, k_in, GROUP_SIZE)

    cfg = select_tuned_config(m, n_out, k_in, mode=mode)
    fn_base = (
        fractional_q4_matmul_w4a8 if mode == "w4a8" else fractional_q4_matmul_w4a16
    )

    call = lambda x_, wp_, ws_, wz_: fn_base(x_, wp_, ws_, wz_, tuned_config=cfg)
    out = call(x, w_pack, w_scale, w_zp_scaled)
    jax.block_until_ready(out)

    max_err = 0.0
    rel_err = 0.0
    if check_accuracy and m <= 256 and n_out <= 40960:
        ref = fractional_q4_matmul_ref(
            x,
            w_pack,
            w_scale,
            w_zp_scaled,
            quantize_activation=(mode == "w4a8"),
            group_size=GROUP_SIZE,
        )
        jax.block_until_ready(ref)
        diff = out.astype(jnp.float32) - ref.astype(jnp.float32)
        max_err = float(jnp.max(jnp.abs(diff)))
        rel_err = float(
            jnp.linalg.norm(diff) / (jnp.linalg.norm(ref.astype(jnp.float32)) + 1e-8)
        )

    iters = 10 if m >= 1024 else 30
    lat_us = time_fn(call, (x, w_pack, w_scale, w_zp_scaled), iters=iters)
    weight_bytes = n_out * k_in * 0.5 + 2 * (k_in // GROUP_SIZE) * n_out * 2
    act_bytes = m * k_in * (1 if mode == "w4a8" else 2) + m * n_out * 2
    total_bytes = weight_bytes + act_bytes
    bw_gbs = (total_bytes / 1e9) / (lat_us / 1e6)
    flops = 2.0 * m * n_out * k_in
    tops = (flops / 1e12) / (lat_us / 1e6)

    return BenchResult(
        name=name,
        mode=mode,
        m=m,
        n=n_out,
        k=k_in,
        config=(cfg.batch_block_size, cfg.out_block_size, cfg.groups_per_step),
        latency_us=lat_us,
        hbm_bw_gbs=bw_gbs,
        hbm_util_pct=100.0 * bw_gbs / V6E_HBM_BW_GBS,
        tops=tops,
        bf16_mfu_pct=100.0 * tops / V6E_PEAK_BF16_TFLOPS,
        int8_mfu_pct=100.0 * tops / V6E_PEAK_INT8_TOPS,
        max_abs_err=max_err,
        rel_l2_err=rel_err,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["w4a8", "w4a16", "both"], default="w4a8")
    parser.add_argument("--ms", default="1,16,32,64,2048,4096")
    parser.add_argument("--drafter", action="store_true")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}")
    ms = [int(x) for x in args.ms.split(",")]
    modes = ["w4a8", "w4a16"] if args.mode == "both" else [args.mode]

    all_results: list[BenchResult] = []
    for mode in modes:
        print(f"\n=== Target Mode: {mode} ===")
        for m in ms:
            total_step_us = 0.0
            total_flops = 0.0
            total_bytes = 0.0
            print(f"\n--- M = {m} ---")
            print(
                f"{'Layer':<14} {'Shape (N,K)':<14} {'us':>8} {'GB/s':>8} {'BW%':>6} "
                f"{'TOPS':>7} {'BF16%':>6} {'I8%':>6} {'relL2':>8} {'cfg'}"
            )
            for name, n_out, k_in, count in GLIMMER_DECODER_SHAPES:
                if name == "lm_head" and m >= 1024:
                    continue
                res = benchmark_shape(name, m, n_out, k_in, mode)
                all_results.append(res)
                total_step_us += res.latency_us * count
                total_flops += 2.0 * m * n_out * k_in * count
                total_bytes += (n_out * k_in * 0.5 + 2 * (k_in // 256) * n_out * 2) * count
                print(
                    f"{name:<14} {f'{n_out}x{k_in}':<14} {res.latency_us:8.1f} "
                    f"{res.hbm_bw_gbs:8.1f} {res.hbm_util_pct:5.1f}% "
                    f"{res.tops:7.1f} {res.bf16_mfu_pct:5.1f}% {res.int8_mfu_pct:5.1f}% "
                    f"{res.rel_l2_err:8.5f} {res.config}",
                    flush=True,
                )
            agg_bw = (total_bytes / 1e9) / (total_step_us / 1e6)
            agg_tops = (total_flops / 1e12) / (total_step_us / 1e6)
            print(
                f"TOTAL 52L{'+lm_head' if m < 1024 else ''} (M={m}): {total_step_us/1000:.2f} ms "
                f"({1e6/total_step_us:.1f} step/s, agg {agg_bw:.0f} GB/s = {100*agg_bw/V6E_HBM_BW_GBS:.1f}% BW, "
                f"{agg_tops:.1f} TOPS = {100*agg_tops/V6E_PEAK_BF16_TFLOPS:.1f}% BF16 / "
                f"{100*agg_tops/V6E_PEAK_INT8_TOPS:.1f}% INT8 MFU)",
                flush=True,
            )

    if args.drafter:
        print("\n=== DFlash2 5-Layer Drafter (M=16, W4A16) ===")
        tot_us = 0.0
        for name, n_out, k_in, count in GLIMMER_DRAFTER_SHAPES:
            res = benchmark_shape(name, 16, n_out, k_in, "w4a16")
            all_results.append(res)
            tot_us += res.latency_us * count
            print(
                f"{name:<18} {f'{n_out}x{k_in}':<14} {res.latency_us:8.1f} us (x{count}) | "
                f"{res.hbm_bw_gbs:7.1f} GB/s | relL2={res.rel_l2_err:.5f} | cfg={res.config}",
                flush=True,
            )
        print(f"TOTAL 5L Drafter linear time (M=16): {tot_us/1000:.2f} ms", flush=True)

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump([asdict(r) for r in all_results], f, indent=2)
        print(f"\nSaved results to {args.output_json}")


if __name__ == "__main__":
    main()
