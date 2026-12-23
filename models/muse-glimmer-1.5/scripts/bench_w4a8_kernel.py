#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark and autotuner for Muse Glimmer 1.5 fractional_q4 W4A8/W4A16
Pallas kernels on Google TPU v6e-1.

Measures:
  1. Bit-exactness vs pure JAX FP32 QAT reference (W4A8 and W4A16).
  2. Achieved HBM bandwidth (GB/s and % of 1,600 GB/s) on decode shapes (M=1..64).
  3. Achieved MXU MFU (TOPS/TFLOPS and % of 1,836 TOPS INT8 / 918 TFLOPS BF16)
     on prefill shapes (M=256..8192).
  4. Projected 52-layer + lm_head decode latency (ms/step) and prefill MFU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp

# Hardware peak specs for Google TPU v6e-1 (Trillium)
V6E_HBM_BW_GBS = 1600.0
V6E_PEAK_INT8_TOPS = 1836.0
V6E_PEAK_BF16_TFLOPS = 918.0

# Muse Glimmer 1.5 30B exact text decoder linear shapes: (name, N, K, count_per_step)
GLIMMER_DECODER_SHAPES = [
    ("qkvg_proj", 8704, 6656, 52),
    ("o_proj", 6656, 4096, 52),
    ("gate_up_proj", 39936, 6656, 52),
    ("down_proj", 6656, 19968, 52),
    ("lm_head", 202048, 6656, 1),
]

GLIMMER_DRAFTER_SHAPES = [
    ("drafter_fc", 6656, 33280, 1),
    ("drafter_q_proj", 4096, 6656, 5),
    ("drafter_kv_proj", 2048, 6656, 5),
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
    config: tuple[int, int, int, int, bool]
    latency_us: float
    hbm_bw_gbs: float
    hbm_util_pct: float
    tops: float
    mfu_pct: float
    max_abs_err: float
    rel_l2_err: float


def make_synthetic_weights(key, n_out: int, k_in: int, group_size: int = 256):
    k1, k2, k3 = jax.random.split(key, 3)
    w_packed_u8 = jax.random.randint(
        k1, (n_out, k_in // 2), 0, 256, dtype=jnp.uint8
    )
    # Signed int4 XOR 0x88 repack
    w_signed_u8 = jnp.bitwise_xor(w_packed_u8, jnp.uint8(0x88))
    w_q = jax.lax.bitcast_convert_type(w_signed_u8, jnp.int4).reshape(n_out, k_in)
    n_groups = k_in // group_size
    w_scale = jax.random.uniform(
        k2, (n_groups, 1, n_out), minval=0.005, maxval=0.05, dtype=jnp.float16
    ).astype(jnp.float32)
    w_offset = jax.random.uniform(
        k3, (n_groups, 1, n_out), minval=-8.5, maxval=-6.5, dtype=jnp.float16
    ).astype(jnp.float32)
    w_zp_scaled = (w_offset + 8.0) * w_scale
    return w_q, w_scale, w_zp_scaled


def time_fn(fn, args, warmup: int = 5, iters: int = 30) -> float:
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
    configs: list,
    check_accuracy: bool = True,
) -> BenchResult:
    from vllm_torchtpu.kernels.quantized_matmul.fractional_q4_kernel import (
        GROUP_SIZE,
        fractional_q4_matmul_ref,
        fractional_q4_matmul_w4a8,
        fractional_q4_matmul_w4a16,
    )

    key = jax.random.PRNGKey(42 + m + n_out + k_in)
    kx, kw = jax.random.split(key)
    x = jax.random.normal(kx, (m, k_in), dtype=jnp.bfloat16)
    w_q, w_scale, w_zp_scaled = make_synthetic_weights(kw, n_out, k_in, GROUP_SIZE)

    ref = None
    if check_accuracy and m <= 256 and n_out <= 40960:
        ref = fractional_q4_matmul_ref(
            x,
            w_q,
            w_scale,
            w_zp_scaled,
            quantize_activation=(mode == "w4a8"),
            group_size=GROUP_SIZE,
        )
        jax.block_until_ready(ref)

    fn_base = (
        fractional_q4_matmul_w4a8 if mode == "w4a8" else fractional_q4_matmul_w4a16
    )

    best: BenchResult | None = None
    weight_bytes = (
        n_out * k_in * 0.5 + 2 * (k_in // GROUP_SIZE) * n_out * 4
    )  # int4 + 2*fp32 scales/zp
    act_bytes = m * k_in * (1 if mode == "w4a8" else 2) + m * n_out * 2
    total_bytes = weight_bytes + act_bytes
    flops = 2.0 * m * n_out * k_in
    peak_ops = V6E_PEAK_INT8_TOPS if mode == "w4a8" else V6E_PEAK_BF16_TFLOPS

    for cfg in configs:
        if k_in % cfg.in_block_size != 0:
            continue
        if cfg.out_block_size % (256 * cfg.n_lane_multiplier) != 0:
            continue
        try:
            call = lambda x_, wq_, ws_, wz_, c=cfg: fn_base(
                x_, wq_, ws_, wz_, tuned_config=c
            )
            out = call(x, w_q, w_scale, w_zp_scaled)
            jax.block_until_ready(out)

            max_err = 0.0
            rel_err = 0.0
            if ref is not None:
                diff = (out.astype(jnp.float32) - ref.astype(jnp.float32))
                max_err = float(jnp.max(jnp.abs(diff)))
                rel_err = float(
                    jnp.linalg.norm(diff)
                    / (jnp.linalg.norm(ref.astype(jnp.float32)) + 1e-8)
                )

            lat_us = time_fn(call, (x, w_q, w_scale, w_zp_scaled))
            bw_gbs = (total_bytes / 1e9) / (lat_us / 1e6)
            tops = (flops / 1e12) / (lat_us / 1e6)
            res = BenchResult(
                name=name,
                mode=mode,
                m=m,
                n=n_out,
                k=k_in,
                config=(
                    cfg.batch_block_size,
                    cfg.out_block_size,
                    cfg.in_block_size,
                    cfg.n_lane_multiplier,
                    cfg.cast_rhs_to_int8,
                ),
                latency_us=lat_us,
                hbm_bw_gbs=bw_gbs,
                hbm_util_pct=100.0 * bw_gbs / V6E_HBM_BW_GBS,
                tops=tops,
                mfu_pct=100.0 * tops / peak_ops,
                max_abs_err=max_err,
                rel_l2_err=rel_err,
            )
            if best is None or res.latency_us < best.latency_us:
                best = res
        except Exception as exc:
            print(f"  [skip] {name} M={m} cfg={cfg}: {exc}", file=sys.stderr)

    assert best is not None, f"No valid config succeeded for {name} M={m}"
    return best


def candidate_configs_for(m: int, n_out: int, k_in: int, autotune: bool):
    from vllm_torchtpu.kernels.quantized_matmul.fractional_q4_kernel import (
        FractionalQ4TunedConfig,
        select_tuned_config,
    )

    if not autotune:
        return [select_tuned_config(m, n_out, k_in)]

    # Candidate grid tailored to TPU v6e-1
    if m <= 32:
        b_list = [max(8, ((m + 7) // 8) * 8)]
        o_list = [256, 512, 1024, 2048]
        i_list = [d for d in [512, 1024, 2048, 3328, 4096, 6656, 9984, 19968] if k_in % d == 0]
        l_list = [1, 2, 4]
    elif m <= 128:
        b_list = [max(16, ((m + 15) // 16) * 16)]
        o_list = [256, 512, 1024, 2048]
        i_list = [d for d in [512, 1024, 2048, 3328, 4096, 6656] if k_in % d == 0]
        l_list = [1, 2, 4]
    else:
        b_list = [b for b in [256, 512, 1024] if b <= max(256, m)]
        o_list = [512, 1024, 2048]
        i_list = [d for d in [512, 1024, 2048, 3328, 4096, 6656] if k_in % d == 0]
        l_list = [1, 2, 4]

    if not i_list:
        i_list = [256]

    cfgs = []
    for bb in b_list:
        for ob in o_list:
            if ob > max(256, n_out):
                continue
            for ib in i_list:
                for lm in l_list:
                    if ob % (256 * lm) != 0:
                        continue
                    cfgs.append(FractionalQ4TunedConfig(bb, ob, ib, lm, True))
                    if m in (1, 16, 4096):
                        cfgs.append(FractionalQ4TunedConfig(bb, ob, ib, lm, False))
    return cfgs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["w4a8", "w4a16", "both"], default="w4a8")
    parser.add_argument(
        "--ms", default="1,16,32,64,256,1024,4096", help="Comma-separated M values"
    )
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}")
    # Verify hardware nibble ordering of bitcast_convert_type(uint8 -> int4):
    # HF fractional_q4 packs low nibble = even col, high nibble = odd col.
    # For byte 0x71 ^ 0x88 = 0xF9: low nibble 0x9 (-7), high nibble 0xF (-1);
    # equivalently raw uint8 0x71 -> low nibble 1, high nibble 7.
    probe = jax.lax.bitcast_convert_type(jnp.array([0x71], dtype=jnp.uint8), jnp.int4)
    probe_vals = [int(x) for x in probe.reshape(-1)]
    print(f"TPU bitcast_convert_type(0x71 -> int4) = {probe_vals} (expect [1, 7] for low-nibble-first)")
    if probe_vals != [1, 7]:
        raise RuntimeError(
            f"Unexpected int4 bitcast nibble order {probe_vals}; swap nibbles in _repack_uint4_to_signed_int4_u8!"
        )
    ms = [int(x) for x in args.ms.split(",")]
    modes = ["w4a8", "w4a16"] if args.mode == "both" else [args.mode]

    all_results: list[BenchResult] = []
    for mode in modes:
        print(f"\n=== Mode: {mode} ===")
        for m in ms:
            total_step_us = 0.0
            total_flops = 0.0
            print(f"\n--- M = {m} ---")
            print(
                f"{'Layer':<14} {'Shape (N,K)':<14} {'us':>8} {'GB/s':>8} {'BW%':>6} "
                f"{'TOPS':>7} {'MFU%':>6} {'relL2':>8} {'cfg'}"
            )
            for name, n_out, k_in, count in GLIMMER_DECODER_SHAPES:
                m_eff = min(m, 32) if name == "lm_head" and m > 128 else m
                cfgs = candidate_configs_for(m_eff, n_out, k_in, args.autotune)
                res = benchmark_shape(name, m_eff, n_out, k_in, mode, cfgs)
                all_results.append(res)
                total_step_us += res.latency_us * count
                total_flops += 2.0 * m_eff * n_out * k_in * count
                print(
                    f"{name:<14} {f'{n_out}x{k_in}':<14} {res.latency_us:8.1f} "
                    f"{res.hbm_bw_gbs:8.1f} {res.hbm_util_pct:5.1f}% "
                    f"{res.tops:7.1f} {res.mfu_pct:5.1f}% {res.rel_l2_err:8.5f} {res.config}"
                )
            peak_ops = V6E_PEAK_INT8_TOPS if mode == "w4a8" else V6E_PEAK_BF16_TFLOPS
            agg_tops = (total_flops / 1e12) / (total_step_us / 1e6)
            print(
                f"TOTAL 52L+lm_head linear time (M={m}): {total_step_us/1000:.2f} ms "
                f"({1e6/total_step_us:.1f} steps/s, agg {agg_tops:.1f} TOPS = "
                f"{100*agg_tops/peak_ops:.1f}% MFU)"
            )

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump([asdict(r) for r in all_results], f, indent=2)
        print(f"\nSaved results to {args.output_json}")


if __name__ == "__main__":
    main()
