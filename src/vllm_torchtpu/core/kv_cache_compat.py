# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""vLLM KV cache spec/group helpers bridging v0.34 and RFC #42449 part 2 APIs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol, cast

import torch
from vllm.config import VllmConfig
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CrossAttentionManager,
    FullAttentionManager,
    MambaManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheSpecKind,
    MambaSpec,
    MLAAttentionSpec,
)

# Optional legacy specs (removed in vLLM RFC #42449 part 2).
import vllm.v1.kv_cache_interface as _kvi

FullAttentionSpec = getattr(_kvi, "FullAttentionSpec", None)
SlidingWindowSpec = getattr(_kvi, "SlidingWindowSpec", None)
EncoderOnlyAttentionSpec = getattr(_kvi, "EncoderOnlyAttentionSpec", None)
UniformTypeKVCacheSpecs = getattr(_kvi, "UniformTypeKVCacheSpecs", None)
_get_kv_cache_spec_kind = getattr(_kvi, "get_kv_cache_spec_kind", None)


class _SlidingWindowMLASpecCompat(MLAAttentionSpec):
    """Fallback placeholder when vLLM RFC #42449 removed SlidingWindowMLASpec."""


class _CircularBufferSpecCompat(KVCacheSpec):
    """Fallback placeholder when vLLM RFC #42449 removed CircularBufferSpec."""


SlidingWindowMLASpec = getattr(
    _kvi, "SlidingWindowMLASpec", _SlidingWindowMLASpecCompat
)
CircularBufferSpec = getattr(
    _kvi, "CircularBufferSpec", _CircularBufferSpecCompat
)


class KVCacheGroupSpecLike(Protocol):
    """Structural contract for `KVCacheGroup`, `KVCacheGroupSpec`, or test stubs."""

    @property
    def layer_names(self) -> Sequence[str]: ...


type KVCacheLayerEntry = KVCacheLayerConfig | KVCacheSpec
type KVCacheGroupEntry = KVCacheGroup | KVCacheGroupSpecLike


def is_uniform_type_spec(spec: object) -> bool:
    """Return True if `spec` is a legacy `UniformTypeKVCacheSpecs` wrapper."""
    return UniformTypeKVCacheSpecs is not None and isinstance(
        spec, UniformTypeKVCacheSpecs
    )


def unwrap_layer_spec(entry: KVCacheLayerEntry) -> KVCacheSpec:
    """Return the underlying `KVCacheSpec` for `entry`."""
    if isinstance(entry, KVCacheLayerConfig):
        return entry.spec
    return entry


def replace_layer_spec[T: KVCacheLayerEntry](entry: T, spec: KVCacheSpec) -> T:
    """Return `entry` with its underlying `KVCacheSpec` replaced by `spec`."""
    if isinstance(entry, KVCacheLayerConfig):
        return cast(T, replace(entry, spec=spec))
    return cast(T, spec)


def mark_entry_as_draft[T: KVCacheLayerEntry](entry: T) -> T:
    """Return `entry` marked with `is_draft=True`."""
    return cast(T, replace(cast(Any, entry), is_draft=True))


def iter_leaf_specs(spec: Any) -> tuple[KVCacheSpec, ...]:
    """Return all leaf `KVCacheSpec`s inside a layer entry, spec, or group."""
    if isinstance(spec, KVCacheGroup):
        return tuple(spec.kv_cache_specs.values())
    if isinstance(spec, KVCacheLayerConfig):
        return (spec.spec,)
    if is_uniform_type_spec(spec):
        leaves: list[KVCacheSpec] = []
        for child in spec.kv_cache_specs.values():
            leaves.extend(iter_leaf_specs(child))
        return tuple(leaves)
    return (spec,)


def group_leaf_specs(group: KVCacheGroupEntry) -> tuple[KVCacheSpec, ...]:
    """Return all leaf `KVCacheSpec`s inside a KV cache group."""
    if isinstance(group, KVCacheGroup) or hasattr(group, "kv_cache_specs"):
        return tuple(cast(Any, group).kv_cache_specs.values())
    return iter_leaf_specs(cast(Any, group).kv_cache_spec)


def group_leaf_entries(group: KVCacheGroupEntry) -> tuple[KVCacheLayerEntry, ...]:
    """Return all per-layer entries inside a KV cache group."""
    if isinstance(group, KVCacheGroup) or (
        hasattr(group, "kv_cache_specs") and hasattr(group, "manager_config")
    ):
        g = cast(KVCacheGroup, group)
        return tuple(
            KVCacheLayerConfig(g.manager_config, s)
            for s in g.kv_cache_specs.values()
        )
    return group_leaf_specs(group)


def group_named_specs(group: KVCacheGroupEntry) -> dict[str, KVCacheSpec]:
    """Return `{layer_name: KVCacheSpec}` for a KV cache group."""
    if isinstance(group, KVCacheGroup) or hasattr(group, "kv_cache_specs"):
        return dict(cast(Any, group).kv_cache_specs)
    spec = cast(Any, group).kv_cache_spec
    if is_uniform_type_spec(spec):
        return dict(spec.kv_cache_specs)
    return {name: spec for name in group.layer_names}


def group_representative_spec(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return one representative leaf `KVCacheSpec` for `group`."""
    if isinstance(group, KVCacheGroup) or hasattr(group, "kv_cache_specs"):
        return next(iter(cast(Any, group).kv_cache_specs.values()))
    spec = cast(Any, group).kv_cache_spec
    if is_uniform_type_spec(spec):
        return spec.first_spec
    return spec


def group_representative_entry(group: KVCacheGroupEntry) -> KVCacheLayerEntry:
    """Return one representative layer entry for `group`."""
    if isinstance(group, KVCacheGroup) or (
        hasattr(group, "kv_cache_specs") and hasattr(group, "manager_config")
    ):
        g = cast(KVCacheGroup, group)
        return KVCacheLayerConfig(g.manager_config, group_representative_spec(g))
    return group_representative_spec(group)


def group_spec_for_builder(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return the spec object passed to `AttentionGroup` and metadata builders."""
    return group_representative_spec(group)


def group_block_size(group: KVCacheGroupEntry) -> int:
    """Return the token block size of `group`."""
    if hasattr(group, "block_size"):
        return int(cast(Any, group).block_size)
    return int(cast(Any, group).kv_cache_spec.block_size)


def group_layer_page_size_bytes(group: KVCacheGroupEntry) -> int:
    """Return the per-layer page size in bytes for `group`."""
    leaves = group_leaf_specs(group)
    return max(int(s.page_size_bytes) for s in leaves)


def is_full_attention_entry(entry: KVCacheLayerEntry) -> bool:
    """Return True if `entry` uses full-attention allocation policy."""
    if isinstance(entry, KVCacheLayerConfig):
        return issubclass(entry.manager_cls, FullAttentionManager)
    if FullAttentionSpec is not None and isinstance(entry, FullAttentionSpec):
        return True
    return isinstance(entry, AttentionSpec) and not isinstance(entry, MambaSpec)


def is_exact_full_attention_entry(entry: KVCacheLayerEntry) -> bool:
    """Return True for plain (non-MLA, non-SWA, non-chunked) full attention."""
    if isinstance(entry, KVCacheLayerConfig):
        return entry.manager_cls is FullAttentionManager and not isinstance(
            entry.spec, MLAAttentionSpec
        )
    if FullAttentionSpec is not None:
        return (
            type(entry) is FullAttentionSpec
            and getattr(entry, "sliding_window", None) is None
            and getattr(entry, "attention_chunk_size", None) is None
        )
    return type(entry) is AttentionSpec


def is_sliding_window_entry(entry: KVCacheLayerEntry) -> bool:
    """Return True if `entry` uses sliding-window allocation policy."""
    if isinstance(entry, KVCacheLayerConfig):
        return issubclass(entry.manager_cls, SlidingWindowManager)
    if SlidingWindowSpec is not None and isinstance(entry, SlidingWindowSpec):
        return True
    return False


def is_encoder_only_spec(spec: KVCacheLayerEntry) -> bool:
    """Return True for encoder-only attention specs."""
    if EncoderOnlyAttentionSpec is not None and isinstance(
        unwrap_layer_spec(spec), EncoderOnlyAttentionSpec
    ):
        return True
    return False


def is_mamba_entry(entry: KVCacheLayerEntry) -> bool:
    """Return True if `entry` represents a Mamba/GDN/KDA state cache."""
    if isinstance(entry, KVCacheLayerConfig):
        return issubclass(entry.manager_cls, MambaManager) or isinstance(
            entry.spec, MambaSpec
        )
    leaves = iter_leaf_specs(entry)
    return bool(leaves) and isinstance(leaves[0], MambaSpec)


def get_sliding_window(entry: KVCacheLayerEntry) -> int | None:
    """Return the sliding window size for a layer entry."""
    if isinstance(entry, KVCacheLayerConfig):
        sw = getattr(entry.manager_config.params, "sliding_window", None)
        if sw is not None:
            return int(sw)
        sw = getattr(entry.spec, "sliding_window", None)
        return int(sw) if sw is not None else None
    leaves = iter_leaf_specs(entry)
    if not leaves:
        return None
    sw = getattr(leaves[0], "sliding_window", None)
    return int(sw) if sw is not None else None


def get_mamba_num_speculative_blocks(entry: KVCacheLayerEntry) -> int:
    """Return the number of speculative Mamba blocks for a layer entry."""
    if isinstance(entry, KVCacheLayerConfig):
        val = getattr(entry.manager_config.params, "num_speculative_blocks", None)
        if val is not None:
            return int(val)
    leaves = iter_leaf_specs(entry)
    if not leaves or not isinstance(leaves[0], MambaSpec):
        return 0
    return int(getattr(leaves[0], "num_speculative_blocks", 0))


def get_mamba_num_prefill_checkpoint_blocks(entry: KVCacheLayerEntry) -> int:
    """Return the number of prefill checkpoint blocks for a Mamba layer entry."""
    if isinstance(entry, KVCacheLayerConfig):
        val = getattr(entry.manager_config.params, "num_prefill_checkpoint_blocks", None)
        if val is not None:
            return int(val)
    leaves = iter_leaf_specs(entry)
    if not leaves or not isinstance(leaves[0], MambaSpec):
        return 0
    return int(getattr(leaves[0], "num_prefill_checkpoint_blocks", 0))


def get_mamba_prefill_checkpoint_alignment(entry: KVCacheLayerEntry) -> int | None:
    """Return the prefill checkpoint alignment for a Mamba layer entry."""
    if isinstance(entry, KVCacheLayerConfig):
        val = getattr(entry.manager_config.params, "prefill_checkpoint_alignment", None)
        if val is not None:
            return val
    leaves = iter_leaf_specs(entry)
    if not leaves or not isinstance(leaves[0], MambaSpec):
        return None
    return getattr(leaves[0], "prefill_checkpoint_alignment", None)


def group_max_num_blocks_per_req(
    group: KVCacheGroupEntry,
    vllm_config: VllmConfig,
    max_len: int | None = None,
) -> int:
    """Return max block-table entries per request for a KV cache group."""
    resolved_max_len = (
        vllm_config.model_config.max_model_len if max_len is None else max_len
    )
    if hasattr(group, "max_num_blocks_per_req"):
        return int(cast(Any, group).max_num_blocks_per_req(vllm_config, resolved_max_len))
    return int(
        cast(Any, group).kv_cache_spec.max_num_blocks_per_req(
            vllm_config, resolved_max_len
        )
    )


def group_spec_kind(group: KVCacheGroupEntry) -> KVCacheSpecKind:
    """Return the `KVCacheSpecKind` for a KV cache group."""
    if _get_kv_cache_spec_kind is not None and hasattr(group, "kv_cache_spec"):
        return _get_kv_cache_spec_kind(cast(Any, group).kv_cache_spec)
    rep = group_representative_spec(group)
    mgr = getattr(group, "manager_cls", None)
    if mgr is not None:
        if issubclass(mgr, MambaManager):
            return KVCacheSpecKind.MAMBA
        if issubclass(mgr, SlidingWindowManager):
            if isinstance(rep, MLAAttentionSpec):
                return KVCacheSpecKind.SLIDING_WINDOW_MLA
            return KVCacheSpecKind.SLIDING_WINDOW
        if issubclass(mgr, ChunkedLocalAttentionManager):
            return KVCacheSpecKind.CHUNKED_LOCAL_ATTENTION
        if issubclass(mgr, SinkFullAttentionManager):
            return KVCacheSpecKind.SINK_FULL_ATTENTION
        if issubclass(mgr, CrossAttentionManager):
            return KVCacheSpecKind.CROSS_ATTENTION
        if issubclass(mgr, FullAttentionManager):
            if isinstance(rep, MLAAttentionSpec):
                return KVCacheSpecKind.MLA_ATTENTION
            return KVCacheSpecKind.FULL_ATTENTION
    if isinstance(rep, MambaSpec):
        return KVCacheSpecKind.MAMBA
    if isinstance(rep, MLAAttentionSpec):
        return KVCacheSpecKind.MLA_ATTENTION
    if isinstance(rep, AttentionSpec):
        return KVCacheSpecKind.FULL_ATTENTION
    return KVCacheSpecKind.UNKNOWN


def can_layers_share_block_table(
    named_entries: Mapping[str, KVCacheLayerEntry],
) -> bool:
    """Return whether `named_entries` can share one KV cache group."""
    if not named_entries:
        return False
    entries = list(named_entries.values())
    if all(isinstance(e, KVCacheLayerConfig) for e in entries):
        first = cast(KVCacheLayerConfig, entries[0])
        if not all(
            cast(KVCacheLayerConfig, e).manager_config == first.manager_config
            and cast(KVCacheLayerConfig, e).spec.block_size == first.spec.block_size
            and cast(KVCacheLayerConfig, e).spec.dcp_sharded == first.spec.dcp_sharded
            for e in entries
        ):
            return False
        specs = [cast(KVCacheLayerConfig, e).spec for e in entries]
        return bool(first.manager_cls.can_share_block_table(specs))
    if UniformTypeKVCacheSpecs is not None:
        return bool(UniformTypeKVCacheSpecs.is_uniform_type(dict(named_entries)))
    return False


_ATTN_SPEC_FIELDS = {
    "block_size",
    "dcp_sharded",
    "block_stride_alignment",
    "tokens_per_state",
    "page_size_padded",
    "max_tp_shards",
    "num_kv_heads",
    "head_size",
    "dtype",
    "head_size_v",
    "kv_quant_mode",
    "num_head_slots",
    "state_content_bytes",
    "head_slot_layout",
    "cache_role",
    "topk_buffer_width",
    "is_index_group_leader",
}


def make_full_attention_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build a full-attention `KVCacheLayerConfig` (RFC #42449) entry."""
    is_draft = bool(kwargs.pop("is_draft", False))
    spec_kwargs = {k: v for k, v in kwargs.items() if k in _ATTN_SPEC_FIELDS}
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **spec_kwargs,
    )
    lc = FullAttentionManager.layer_config(spec)
    return replace(lc, is_draft=is_draft) if is_draft else lc


def make_sliding_window_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    sliding_window: int,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build a sliding-window `KVCacheLayerConfig` (RFC #42449) entry."""
    is_draft = bool(kwargs.pop("is_draft", False))
    spec_kwargs = {k: v for k, v in kwargs.items() if k in _ATTN_SPEC_FIELDS}
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **spec_kwargs,
    )
    lc = SlidingWindowManager.layer_config(spec, sliding_window=sliding_window)
    return replace(lc, is_draft=is_draft) if is_draft else lc


def make_mla_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build an MLA `KVCacheLayerConfig` (RFC #42449) entry."""
    is_draft = bool(kwargs.pop("is_draft", False))
    mla_fields = _ATTN_SPEC_FIELDS | {"cache_dtype_str", "alignment", "model_version"}
    spec_kwargs = {k: v for k, v in kwargs.items() if k in mla_fields}
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **spec_kwargs,
    )
    lc = FullAttentionManager.layer_config(spec)
    return replace(lc, is_draft=is_draft) if is_draft else lc
