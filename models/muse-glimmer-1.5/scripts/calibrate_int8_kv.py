#!/usr/bin/env python3
"""Calibrate per-layer static INT8 KV cache scales for Muse Glimmer 1.5.

Muse Glimmer 1.5 uses a 3:1 hybrid attention architecture:
  - 39 Sliding-Window (SWA-2048) RoPE layers -> kept in BF16 (small fixed KV)
  - 13 Global NoPE layers (indices 3, 7, 11, ..., 51) -> quantized to INT8

Static per-tensor symmetric INT8 quantization stores:
    q = clip(round(x / scale), -127, 127)
so setting scale = percentile(|x|, 99.99) / 127.0 prevents clipping outliers
while preserving maximum dynamic range (far better than default scale=1.0).

Outputs a JSON file consumed by `VLLM_TPU_INT8_KV_SCALES_PATH`:
  {
    "model": "meta-models/Muse-Glimmer-1.5-30B-INT4",
    "percentile": 99.99,
    "global_layer_indices": [3, 7, 11, ..., 51],
    "default_k_scale": ...,
    "default_v_scale": ...,
    "layers": {
      "language_model.model.layers.3.self_attn.attn": {"k_scale": ..., "v_scale": ...},
      ...
    }
  }
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

GLOBAL_LAYER_INDICES = list(range(3, 52, 4))  # 13 global NoPE layers

CALIBRATION_PROMPTS = [
    (
        "Write a detailed technical analysis of memory-bandwidth-bound vs "
        "compute-bound regimes in transformer inference on systolic-array TPUs, "
        "comparing W4A8 INT4/INT8 quantized matrix multiplication with BF16 "
        "attention across sequence lengths from 1K to 128K tokens."
    ),
    (
        "Implement a lock-free concurrent ring buffer in C++20 with acquire-release "
        "memory ordering, cache-line padding to prevent false sharing, and unit "
        "tests covering wrap-around and multi-producer contention."
    ),
    (
        "Prove that for every positive integer n, the sum of the first n odd "
        "squares equals n(2n-1)(2n+1)/3, then derive the closed form for the sum "
        "of cubes of odd integers and verify for n=1..5."
    ),
    (
        "Summarize the architectural differences between sliding-window RoPE "
        "attention layers and global NoPE layers in hybrid long-context language "
        "models, including implications for KV cache quantization sensitivity."
    ),
    (
        "Translate the following engineering specification into a structured JSON "
        "schema with strict validation rules, error codes, and retry policies: "
        "Distributed KV cache tiering across HBM, host DRAM, and NVMe storage."
    ),
]


def calibrate_with_vllm(
    model_path: str,
    output_path: str,
    percentile: float = 99.99,
    max_model_len: int = 4096,
) -> dict:
    """Run BF16 forward passes on calibration prompts and hook K/V tensors."""
    import torch
    from vllm import LLM, SamplingParams

    k_samples: dict[str, list[np.ndarray]] = {}
    v_samples: dict[str, list[np.ndarray]] = {}
    hooks = []

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        max_model_len=max_model_len,
        enforce_eager=True,
        gpu_memory_utilization=0.80,
    )

    # Locate the underlying torch model in V1 engine worker.
    model = None
    try:
        worker = llm.llm_engine.model_executor.driver_worker
        model = worker.model_runner.model
    except Exception:
        pass

    if model is None:
        raise RuntimeError(
            "Could not locate driver_worker.model_runner.model for hooking; "
            "run with VLLM_ENABLE_V1_MULTIPROCESSING=0."
        )

    def make_hook(layer_name: str):
        def _hook(_module, args, _output):
            # Attention.forward(query, key, value, ...)
            if len(args) >= 3 and args[1] is not None and args[2] is not None:
                k_abs = args[1].detach().float().abs().cpu().numpy().ravel()
                v_abs = args[2].detach().float().abs().cpu().numpy().ravel()
                # Subsample deterministically to bound host memory.
                stride = max(1, k_abs.size // 65536)
                k_samples.setdefault(layer_name, []).append(k_abs[::stride])
                v_samples.setdefault(layer_name, []).append(v_abs[::stride])

        return _hook

    for name, module in model.named_modules():
        if not name.endswith(".self_attn.attn"):
            continue
        # Only calibrate the 13 global layers (and record any others if present).
        layer_idx = None
        for part in name.split("."):
            if part.isdigit():
                layer_idx = int(part)
        if layer_idx in GLOBAL_LAYER_INDICES:
            hooks.append(module.register_forward_hook(make_hook(name)))

    if not hooks:
        raise RuntimeError("No global .self_attn.attn layers found to hook!")

    try:
        params = SamplingParams(temperature=0.0, max_tokens=64)
        outputs = llm.generate(CALIBRATION_PROMPTS, params)
        for idx, out in enumerate(outputs[:2]):
            txt = out.outputs[0].text.strip().replace("\n", " ")[:180]
            print(f"  [Sample {idx}] {txt}", flush=True)
    finally:
        for h in hooks:
            h.remove()

    layer_scales: dict[str, dict[str, float]] = {}
    all_k_scales = []
    all_v_scales = []
    for name in sorted(k_samples):
        k_cat = np.concatenate(k_samples[name])
        v_cat = np.concatenate(v_samples[name])
        k_max = float(np.percentile(k_cat, percentile))
        v_max = float(np.percentile(v_cat, percentile))
        k_scale = max(k_max / 127.0, 1e-5)
        v_scale = max(v_max / 127.0, 1e-5)
        layer_scales[name] = {
            "k_scale": round(k_scale, 7),
            "v_scale": round(v_scale, 7),
            "k_p_absmax": round(k_max, 5),
            "v_p_absmax": round(v_max, 5),
        }
        all_k_scales.append(k_scale)
        all_v_scales.append(v_scale)
        print(
            f"  {name}: k_p{percentile}={k_max:.4f} (scale={k_scale:.6f}) | "
            f"v_p{percentile}={v_max:.4f} (scale={v_scale:.6f})"
        )

    result = {
        "model": model_path,
        "percentile": percentile,
        "global_layer_indices": GLOBAL_LAYER_INDICES,
        "default_k_scale": round(float(np.median(all_k_scales)), 7),
        "default_v_scale": round(float(np.median(all_v_scales)), 7),
        "layers": layer_scales,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nSaved calibrated INT8 KV scales -> {output_path}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate per-layer INT8 KV scales for Muse Glimmer 1.5."
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_PATH", "meta-models/Muse-Glimmer-1.5-30B-INT4"),
    )
    parser.add_argument(
        "--output",
        default="models/muse-glimmer-1.5/int8_kv_scales.json",
    )
    parser.add_argument("--percentile", type=float, default=99.99)
    parser.add_argument("--max-model-len", type=int, default=4096)
    args = parser.parse_args()

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    calibrate_with_vllm(
        model_path=args.model,
        output_path=args.output,
        percentile=args.percentile,
        max_model_len=args.max_model_len,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
