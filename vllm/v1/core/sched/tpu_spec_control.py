# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vllm-tpu contributors
"""Per-request speculative decoding control via ``vllm_xargs``.

Allows switching speculative width and Tree-DFlash2 on or off per request
without restarting the vLLM server:

  - ``"vllm_xargs": {"spec_k": 0}``:
      Bypass speculative decoding completely (0 draft tokens, drafter skipped
      when all scheduled requests have spec_k == 0 -> ~10 ms/step baseline).
  - ``"vllm_xargs": {"spec_k": 1..K}``:
      Cap verified draft width to ``k`` tokens per step.
  - ``"vllm_xargs": {"tree_dflash2": true|false}``:
      Toggle Tree-DFlash2 candidate tree expansion at runtime.
  - ``"vllm_xargs": {"tree_size": 16|24|32|48}``:
      Optional draft tree node budget (including root anchor).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from vllm.exceptions import VLLMValidationError


@dataclass(frozen=True)
class RequestSpecControl:
    spec_k: int | None = None
    tree_dflash2: bool | None = None
    tree_size: int | None = None


def parse_request_spec_control(
    extra_args: dict | None,
    max_spec_tokens: int,
) -> RequestSpecControl:
    """Parse and validate per-request speculative overrides from SamplingParams.extra_args."""
    if not extra_args:
        return RequestSpecControl()

    spec_k: int | None = None
    if "spec_k" in extra_args and extra_args["spec_k"] is not None:
        val = extra_args["spec_k"]
        if type(val) is not int or val < 0:
            raise VLLMValidationError(
                "vllm_xargs.spec_k must be a nonnegative integer",
                parameter="vllm_xargs.spec_k",
            )
        if max_spec_tokens > 0 and val > max_spec_tokens:
            raise VLLMValidationError(
                f"vllm_xargs.spec_k ({val}) exceeds configured num_speculative_tokens ({max_spec_tokens})",
                parameter="vllm_xargs.spec_k",
            )
        spec_k = val

    tree_dflash2: bool | None = None
    if "tree_dflash2" in extra_args and extra_args["tree_dflash2"] is not None:
        val = extra_args["tree_dflash2"]
        if isinstance(val, bool):
            tree_dflash2 = val
        elif isinstance(val, int) and val in (0, 1):
            tree_dflash2 = bool(val)
        elif isinstance(val, str) and val.lower() in ("true", "false", "1", "0"):
            tree_dflash2 = val.lower() in ("true", "1")
        else:
            raise VLLMValidationError(
                "vllm_xargs.tree_dflash2 must be a boolean",
                parameter="vllm_xargs.tree_dflash2",
            )

    tree_size: int | None = None
    if "tree_size" in extra_args and extra_args["tree_size"] is not None:
        val = extra_args["tree_size"]
        if isinstance(val, str) and val.isdigit():
            val = int(val)
        if type(val) is not int or val < 2 or val > 64:
            raise VLLMValidationError(
                "vllm_xargs.tree_size must be an integer in [2, 64]",
                parameter="vllm_xargs.tree_size",
            )
        tree_size = val

    return RequestSpecControl(
        spec_k=spec_k,
        tree_dflash2=tree_dflash2,
        tree_size=tree_size,
    )


def default_tree_dflash2_enabled() -> bool:
    return os.environ.get("VLLM_TPU_TREE_DFLASH2", "0") == "1"


def default_tree_size() -> int:
    return int(os.environ.get("VLLM_TPU_TREE_DFLASH2_SIZE", "32"))
