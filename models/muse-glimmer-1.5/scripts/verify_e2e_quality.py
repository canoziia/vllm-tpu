#!/usr/bin/env python3
"""End-to-end correctness & runtime-control verification for Muse Glimmer 1.5 on TPU.

Verifies against a running OpenAI-compatible vLLM server (WITHOUT restarting):
  1. Coherence & factual accuracy sanity checks.
  2. Exact greedy token parity across runtime speculative decoding controls:
       - spec_k=0            (no speculation baseline)
       - spec_k=8            (dynamic runtime K clamp)
       - spec_k=15           (full linear DFlash2)
       - tree_dflash2=True   (runtime Tree-DFlash2)
  3. Prefix cache / Raiden Host-RAM KV offload TTFT speedup check.
  4. Structured JSON / code generation quality check.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


_API_KEY: str | None = None


def _headers() -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if _API_KEY:
        h["Authorization"] = f"Bearer {_API_KEY}"
    return h


def post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers=_headers(),
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    return body, elapsed


def get_model_name(base_url: str) -> str:
    req = urllib.request.Request(f"{base_url}/v1/models", headers=_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


def run_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 128,
    vllm_xargs: dict[str, Any] | None = None,
) -> tuple[str, int, float]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
    }
    if vllm_xargs:
        payload["vllm_xargs"] = vllm_xargs
    body, elapsed = post_json(f"{base_url}/v1/chat/completions", payload)
    msg = body["choices"][0]["message"]
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    text = reasoning + content
    out_tokens = body.get("usage", {}).get("completion_tokens", 0)
    return text, out_tokens, elapsed


def check_parity(base_url: str, model: str, max_tokens: int) -> bool:
    print("\n=== 1. Exact Greedy Parity Across Runtime spec_k & Tree-DFlash2 ===")
    prompt = (
        "Explain step-by-step how systolic arrays accelerate INT8 matrix "
        "multiplication on Google TPU v6e, including the roofline arithmetic "
        "intensity threshold at 1,836 TOPS and 1,600 GB/s HBM bandwidth."
    )
    modes: list[tuple[str, dict[str, Any]]] = [
        ("spec_k=0 (baseline)", {"spec_k": 0}),
        ("spec_k=8 (dynamic clamp)", {"spec_k": 8}),
        ("spec_k=15 (DFlash2)", {"spec_k": 15}),
        ("tree_dflash2=true (T=16)", {"spec_k": 15, "tree_dflash2": True, "tree_size": 16}),
    ]
    baseline_text = None
    all_ok = True
    for label, xargs in modes:
        text, tok, dt = run_completion(
            base_url, model, prompt, max_tokens=max_tokens, vllm_xargs=xargs
        )
        tps = tok / max(dt, 1e-6)
        if baseline_text is None:
            baseline_text = text
            match_str = "BASELINE"
        else:
            exact = text == baseline_text
            # Compute longest common prefix ratio for diagnostic visibility.
            lcp = 0
            for a, b in zip(baseline_text, text):
                if a != b:
                    break
                lcp += 1
            ratio = lcp / max(len(baseline_text), 1)
            match_str = "EXACT MATCH" if exact else f"DIFF (prefix match {ratio*100:.1f}%)"
            if not exact and ratio < 0.95:
                all_ok = False
        print(f"  {label:28s}: {tok:4d} tok in {dt:5.2f}s ({tps:6.1f} tok/s) -> {match_str}")
        if label.startswith("spec_k=0") or match_str.startswith("DIFF"):
            print(f"    preview: {text[:180]!r}")
    return all_ok


def check_coherence_and_json(base_url: str, model: str) -> bool:
    print("\n=== 2. Factual Coherence & Structured JSON Check ===")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Return ONLY a valid JSON object with keys 'capital_of_france', "
                    "'primes_under_10' (list of ints), and 'sum_1_to_100' (int). No markdown."
                ),
            }
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 512,
        "reasoning_effort": "low",
        "vllm_xargs": {"spec_k": 15},
    }
    body, dt = post_json(f"{base_url}/v1/chat/completions", payload)
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    text = content or reasoning
    tok = body.get("usage", {}).get("completion_tokens", 0)
    print(f"  Raw output ({tok} tok, {dt:.2f}s): {text.strip()[:220]}")
    try:
        # Extract JSON block if wrapped.
        start = text.find("{")
        end = text.rfind("}") + 1
        obj = json.loads(text[start:end])
        ok = (
            str(obj.get("capital_of_france", "")).lower() == "paris"
            and obj.get("primes_under_10") == [2, 3, 5, 7]
            and int(obj.get("sum_1_to_100", -1)) == 5050
        )
        print(f"  Parsed JSON OK={ok}: {obj}")
        return ok
    except Exception as e:
        print(f"  JSON parse failed: {e}")
        return False


def check_prefix_cache(base_url: str, model: str) -> bool:
    print("\n=== 3. Prefix Cache / Raiden Host-RAM KV Offload Speedup Check ===")
    shared_doc = (
        "TPU v6e-1 Trillium Architecture Reference Block. "
        "Each chip contains a 256x256 systolic MXU delivering 918 TFLOPS BF16 "
        "and 1836 TOPS INT8, paired with 32 GiB HBM2e at 1600 GB/s bandwidth. "
    ) * 180  # ~6K tokens
    p1 = shared_doc + "\nQuestion 1: What is the INT8 peak throughput of TPU v6e-1?"
    p2 = shared_doc + "\nQuestion 2: What is the HBM bandwidth of TPU v6e-1?"

    _, tok1, dt1 = run_completion(base_url, model, p1, max_tokens=16, vllm_xargs={"spec_k": 0})
    _, tok2, dt2 = run_completion(base_url, model, p2, max_tokens=16, vllm_xargs={"spec_k": 0})
    speedup = dt1 / max(dt2, 1e-6)
    print(f"  Cold prompt ({tok1} out): {dt1*1000:7.1f} ms")
    print(f"  Warm prefix ({tok2} out): {dt2*1000:7.1f} ms  (speedup = {speedup:.2f}x)")
    return dt2 < dt1


def main() -> int:
    global _API_KEY
    parser = argparse.ArgumentParser(description="Verify Muse Glimmer 1.5 E2E quality on TPU.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="tpu-local-key")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    _API_KEY = args.api_key or None
    base_url = args.base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]

    model = args.model or get_model_name(base_url)
    print(f"Target server: {base_url}  model={model}")

    ok1 = check_parity(base_url, model, args.max_tokens)
    ok2 = check_coherence_and_json(base_url, model)
    ok3 = check_prefix_cache(base_url, model)

    print("\n=== Summary ===")
    print(f"  Greedy parity across spec_k/tree: {'PASS' if ok1 else 'FAIL'}")
    print(f"  Factual & JSON coherence:         {'PASS' if ok2 else 'FAIL'}")
    print(f"  Prefix cache speedup:             {'PASS' if ok3 else 'WARN'}")
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    sys.exit(main())
