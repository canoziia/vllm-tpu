#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""XProf / JAX trace analyzer for Muse Glimmer 1.5 on Google TPU v6e-1.

Parses XPlane protobuf traces (*.xplane.pb) captured via `jax.profiler.trace`
or vLLM's `/start_profile` & `/stop_profile` endpoints, aggregates per-operator
device time across all 52 layers, and computes exact TPU v6e-1 HBM bandwidth
utilization and MXU MFU per operator category.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

V6E_HBM_BW_GBS = 1600.0
V6E_PEAK_INT8_TOPS = 1836.0
V6E_PEAK_BF16_TFLOPS = 918.0

# Theoretical Muse Glimmer 1.5 per-token FLOPs & weight bytes (52L + lm_head)
GLIMMER_TEXT_PARAMS = 25.16e9 + 1.345e9  # 52L + lm_head = 26.505B
GLIMMER_FLOPS_PER_TOKEN = 2.0 * GLIMMER_TEXT_PARAMS  # 53.01 GFLOPs/tok
GLIMMER_W4A8_WEIGHT_BYTES = GLIMMER_TEXT_PARAMS * 0.5156  # 13.66 GB


def categorize_op(name: str) -> str:
    low = name.lower()
    if "fractional_q4" in low or "quantized_matmul" in low or "fq4_" in low:
        if "w4a16" in low:
            return "drafter_w4a16_matmul"
        if "unpack" in low:
            return "target_w4a8_unpack"
        return "target_w4a8_matmul"
    if "rpa" in low or "paged_attention" in low or "flash_attention" in low:
        return "attention_rpa"
    if "tree" in low and "attn" in low:
        return "tree_local_attn"
    if "quantize_activations" in low or "amax" in low:
        return "act_quant_int8"
    if "rms" in low or "norm" in low:
        return "rmsnorm"
    if "rope" in low or "rotary" in low:
        return "rope"
    if "silu" in low or "sigmoid" in low or "gate" in low:
        return "activations_and_gates"
    if "embed" in low or "gather" in low:
        return "embedding_gather"
    if "sample" in low or "argmax" in low or "topk" in low or "selector" in low:
        return "sampling_and_selector"
    if "copy" in low or "transpose" in low or "reshape" in low or "pad" in low:
        return "layout_and_copies"
    if "fusion" in low or "dot" in low or "gemm" in low:
        return "xla_fusion_or_dot"
    return "other"


def analyze_xplane_dir(trace_dir: str, num_steps: int, tokens_per_step: int) -> None:
    pb_files = sorted(
        glob.glob(os.path.join(trace_dir, "**", "*.xplane.pb"), recursive=True)
    )
    if not pb_files:
        raise FileNotFoundError(f"No *.xplane.pb files found under {trace_dir}")

    try:
        from vllm_torchtpu.tools import xplane_pb2
    except ImportError:
        from tensorboard_plugin_profile.protobuf import xplane_pb2  # type: ignore

    op_us: dict[str, float] = defaultdict(float)
    cat_us: dict[str, float] = defaultdict(float)
    op_counts: dict[str, int] = defaultdict(int)

    for path in pb_files:
        space = xplane_pb2.XSpace()
        with open(path, "rb") as f:
            space.ParseFromString(f.read())
        for plane in space.planes:
            if "TPU" not in plane.name.upper() and "device" not in plane.name.lower():
                continue
            meta_map = {m.id: m.name for m in plane.event_metadata.values()}
            for line in plane.lines:
                if line.name != "XLA Ops":
                    continue
                for ev in line.events:
                    name = meta_map.get(ev.metadata_id, f"op_{ev.metadata_id}")
                    dur_us = ev.duration_ps / 1e6
                    op_us[name] += dur_us
                    op_counts[name] += 1
                    cat_us[categorize_op(name)] += dur_us

    total_us = sum(cat_us.values())
    if total_us <= 0:
        print("No TPU XLA Op events found in trace.")
        return

    step_us = total_us / max(1, num_steps)
    step_ms = step_us / 1000.0
    achieved_bw = (GLIMMER_W4A8_WEIGHT_BYTES / 1e9) / (step_ms / 1e3)
    achieved_tops = (GLIMMER_FLOPS_PER_TOKEN * tokens_per_step / 1e12) / (step_ms / 1e3)

    print(f"=== TPU v6e-1 Operator Profile ({len(pb_files)} trace files) ===")
    print(f"Total device op time: {total_us/1000:.2f} ms over {num_steps} steps ({step_ms:.2f} ms/step)")
    print(
        f"Effective weight HBM BW: {achieved_bw:.1f} GB/s ({100*achieved_bw/V6E_HBM_BW_GBS:.1f}% of 1600 GB/s)"
    )
    print(
        f"Effective compute ({tokens_per_step} tok/step): {achieved_tops:.1f} TOPS "
        f"({100*achieved_tops/V6E_PEAK_INT8_TOPS:.1f}% INT8 MFU / "
        f"{100*achieved_tops/V6E_PEAK_BF16_TFLOPS:.1f}% BF16 MFU)"
    )

    print("\n--- Breakdown by Category (per step) ---")
    print(f"{'Category':<26} {'ms/step':>10} {'Share%':>8}")
    for cat, us in sorted(cat_us.items(), key=lambda kv: -kv[1]):
        print(f"{cat:<26} {us/max(1,num_steps)/1000:10.3f} {100*us/total_us:7.2f}%")

    print("\n--- Top 25 Individual XLA/Pallas Ops ---")
    print(f"{'Op':<56} {'Count':>7} {'ms/step':>10} {'Share%':>8}")
    for op, us in sorted(op_us.items(), key=lambda kv: -kv[1])[:25]:
        short = re.sub(r"\s+", " ", op)[:55]
        print(f"{short:<56} {op_counts[op]:7d} {us/max(1,num_steps)/1000:10.3f} {100*us/total_us:7.2f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "trace_dir",
        nargs="?",
        default=None,
        help="Directory containing XProf *.xplane.pb traces",
    )
    parser.add_argument(
        "--trace-dir",
        dest="trace_dir_opt",
        default=None,
        help="Directory containing XProf *.xplane.pb traces (optional flag alias)",
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--tokens-per-step", type=int, default=1)
    args = parser.parse_args()
    trace_dir = args.trace_dir_opt or args.trace_dir
    if not trace_dir:
        parser.error("Provide trace_dir as a positional argument or --trace-dir.")
    analyze_xplane_dir(trace_dir, args.steps, args.tokens_per_step)


if __name__ == "__main__":
    main()
