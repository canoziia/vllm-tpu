# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-isolated CPU vision encoder worker for MuseGlimmer.

Runs the CPU-offloaded MuseGlimmer vision tower (ViT + adapter + projection +
RMSNorm) in a dedicated lightweight Python subprocess with zero vLLM / TPU /
torch.compile imports so:
  1. Heavy high-res vision encoding never blocks EngineCore or concurrent
     text/decode streams.
  2. EngineCore's lazy torch.compile / torch.fx.symbolic_trace (which globally
     monkey-patches nn.Module.__call__ in-process) can never collide with
     concurrent CPU vision forward passes.
  3. Vision CPU thread-pool sizing (torch.set_num_threads) and the Python GIL
     are completely isolated from EngineCore's step loop.
"""

from __future__ import annotations

import ctypes
import math
import os
import pickle
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

_NAME_BY_DTYPE: dict[torch.dtype, str] = {v: k for k, v in _DTYPE_BY_NAME.items()}


def _send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("!Q", len(payload)))
    sock.sendall(payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            return None
        got += r
    return bytes(buf)


def _recv_frame(sock: socket.socket) -> bytes | None:
    hdr = _recv_exact(sock, 8)
    if hdr is None:
        return None
    (length,) = struct.unpack("!Q", hdr)
    return _recv_exact(sock, length)


def tensor_to_wire(t: torch.Tensor) -> tuple[tuple[int, ...], str, bytes]:
    t_cpu = t.detach().cpu().contiguous()
    dtype_name = _NAME_BY_DTYPE.get(t_cpu.dtype)
    if dtype_name is None:
        t_cpu = t_cpu.to(torch.float32).contiguous()
        dtype_name = "float32"
    raw = t_cpu.view(torch.uint8).numpy().tobytes()
    return tuple(t_cpu.shape), dtype_name, raw


def wire_to_tensor(shape: tuple[int, ...], dtype_name: str, raw: bytes) -> torch.Tensor:
    dtype = _DTYPE_BY_NAME[dtype_name]
    if not raw:
        return torch.empty(shape, dtype=dtype)
    # torch.frombuffer on bytearray gives a writable, owned CPU tensor with
    # zero extra copies beyond the bytearray allocation.
    return torch.frombuffer(bytearray(raw), dtype=dtype).view(*shape)


def _set_pdeathsig() -> None:
    """Ensure Linux kills the worker automatically if EngineCore exits."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU mirror of MuseGlimmer vision tower (bit-exact with model.py)
# ---------------------------------------------------------------------------


def _make_2d_rope(
    head_dim: int, height: torch.Tensor, width: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (
        10000.0
        ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
    )
    freq_w = torch.outer(width, inv_freq)
    freq_h = torch.outer(height, inv_freq)
    freqs = torch.cat([freq_w, freq_h], dim=-1)
    return torch.cos(freqs), torch.sin(freqs)


def _get_pos_emb(
    pos_table: torch.Tensor,
    pos_emb_height: int,
    pos_emb_width: int,
    use_ij_pos_encoding: bool,
    grid_height: int,
    grid_width: int,
) -> torch.Tensor:
    if not use_ij_pos_encoding:
        grid_height, grid_width = grid_width, grid_height
    h_grid = (np.arange(grid_height, dtype=np.float32) + np.float32(0.5)) * (
        np.float32(pos_emb_height / grid_height)
    ) - np.float32(0.5)
    w_grid = (np.arange(grid_width, dtype=np.float32) + np.float32(0.5)) * (
        np.float32(pos_emb_width / grid_width)
    ) - np.float32(0.5)
    h_floor = np.floor(h_grid).astype(np.int64)
    w_floor = np.floor(w_grid).astype(np.int64)
    h_ceil = h_floor + 1
    w_ceil = w_floor + 1
    h_frac = h_grid - h_floor.astype(np.float32)
    w_frac = w_grid - w_floor.astype(np.float32)

    h_floor_valid = (h_floor >= 0) & (h_floor < pos_emb_height)
    h_ceil_valid = (h_ceil >= 0) & (h_ceil < pos_emb_height)
    w_floor_valid = (w_floor >= 0) & (w_floor < pos_emb_width)
    w_ceil_valid = (w_ceil >= 0) & (w_ceil < pos_emb_width)
    h_floor = h_floor.clip(0, pos_emb_height - 1)
    h_ceil = h_ceil.clip(0, pos_emb_height - 1)
    w_floor = w_floor.clip(0, pos_emb_width - 1)
    w_ceil = w_ceil.clip(0, pos_emb_width - 1)

    h_floor_offset = h_floor * pos_emb_width
    h_ceil_offset = h_ceil * pos_emb_width
    indices = np.stack(
        [
            (h_floor_offset[:, None] + w_floor[None, :]).reshape(-1),
            (h_floor_offset[:, None] + w_ceil[None, :]).reshape(-1),
            (h_ceil_offset[:, None] + w_floor[None, :]).reshape(-1),
            (h_ceil_offset[:, None] + w_ceil[None, :]).reshape(-1),
        ]
    )
    weights = np.stack(
        [
            (
                (1 - h_frac)[:, None]
                * (1 - w_frac)[None, :]
                * (h_floor_valid[:, None] & w_floor_valid[None, :])
            ).reshape(-1),
            (
                (1 - h_frac)[:, None]
                * w_frac[None, :]
                * (h_floor_valid[:, None] & w_ceil_valid[None, :])
            ).reshape(-1),
            (
                h_frac[:, None]
                * (1 - w_frac)[None, :]
                * (h_ceil_valid[:, None] & w_floor_valid[None, :])
            ).reshape(-1),
            (
                h_frac[:, None]
                * w_frac[None, :]
                * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
            ).reshape(-1),
        ]
    )
    return (
        pos_table[torch.from_numpy(indices)]
        * torch.from_numpy(weights)[..., None]
    ).sum(0)


def _get_sparse_permutation(
    pos_emb_height: int,
    pos_emb_width: int,
    grid_height: int,
    grid_width: int,
) -> tuple[np.ndarray, list[int]]:
    block_height = pos_emb_height
    block_width = pos_emb_width
    padded_height = math.ceil(grid_height / block_height) * block_height
    padded_width = math.ceil(grid_width / block_width) * block_width
    indices = np.arange(grid_height * grid_width).reshape(grid_height, grid_width)
    indices = np.pad(
        indices,
        ((0, padded_height - grid_height), (0, padded_width - grid_width)),
        constant_values=-1,
    )
    indices = indices.reshape(
        padded_height // block_height,
        block_height,
        padded_width // block_width,
        block_width,
    )
    indices = indices.transpose(0, 2, 1, 3).reshape(-1)
    valid = (indices != -1).reshape(-1, block_height * block_width)
    return indices[indices != -1], valid.sum(axis=1).tolist()


def _pool_video_features(
    hidden_states: torch.Tensor,
    grids: Sequence[tuple[int, int]],
    pool_factor: int,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    dim = hidden_states.shape[-1]
    pooled_chunks: list[torch.Tensor] = []
    pooled_grids: list[tuple[int, int]] = []
    offset = 0
    for grid_height, grid_width in grids:
        n = grid_height * grid_width
        ph = grid_height // pool_factor
        pw = grid_width // pool_factor
        chunk = (
            hidden_states[offset : offset + n]
            .view(ph, pool_factor, pw, pool_factor, dim)
            .float()
            .mean(dim=(1, 3))
            .to(hidden_states.dtype)
            .reshape(-1, dim)
        )
        pooled_chunks.append(chunk)
        pooled_grids.append((ph, pw))
        offset += n
    return torch.cat(pooled_chunks, dim=0), pooled_grids


def _get_pixel_shuffle_order(
    merge_size: int, grid_height: int, grid_width: int
) -> np.ndarray:
    order = np.arange(grid_height * grid_width).reshape(
        grid_height // merge_size, merge_size, grid_width // merge_size, merge_size
    )
    return order.transpose(0, 2, 1, 3).reshape(-1)


def _forward_chunk_cpu(
    state: dict[str, Any],
    pixel_values: torch.Tensor,
    grids: Sequence[tuple[int, int]],
    pool_factor: int,
    has_sparse_layers: bool,
) -> torch.Tensor:
    cfg = state["config"]
    hidden_size: int = cfg["hidden_size"]
    num_heads: int = cfg["num_heads"]
    head_dim: int = cfg["head_dim"]
    merge_size: int = cfg["merge_size"]
    pos_emb_height: int = cfg["pos_emb_height"]
    pos_emb_width: int = cfg["pos_emb_width"]
    use_ij_pos_encoding: bool = cfg["use_ij_pos_encoding"]
    layer_types: list[str] = cfg["layer_types"]

    t_start = time.perf_counter()
    dtype = state["conv1_weight"].dtype
    orig_patches = int(pixel_values.shape[0])

    global_seq_lens = [gh * gw for gh, gw in grids]
    layouts: dict[
        tuple[int, int],
        tuple[np.ndarray, np.ndarray, tuple[np.ndarray, list[int]] | None],
    ] = {}
    heights: list[np.ndarray] = []
    widths: list[np.ndarray] = []
    window_orders: list[np.ndarray] = []
    sparse_seq_lens: list[int] = []
    offset = 0
    for grid in grids:
        gh, gw = grid
        if grid not in layouts:
            rows, cols = np.divmod(np.arange(gh * gw), gw)
            layouts[grid] = (
                rows + 1,
                cols + 1,
                _get_sparse_permutation(pos_emb_height, pos_emb_width, gh, gw)
                if has_sparse_layers
                else None,
            )
        height, width, sparse_layout = layouts[grid]
        heights.append(height)
        widths.append(width)
        if sparse_layout is not None:
            window_order, seq_lens = sparse_layout
            window_orders.append(offset + window_order)
            sparse_seq_lens.extend(seq_lens)
        offset += gh * gw

    pv_cpu = pixel_values.to(dtype=dtype)
    pos_table = state["positional_embedding_vlm"]
    pos_embs = {
        grid: _get_pos_emb(
            pos_table, pos_emb_height, pos_emb_width, use_ij_pos_encoding, *grid
        ).to(dtype)
        for grid in layouts
    }
    pos_cpu = torch.cat([pos_embs[grid] for grid in grids], dim=0)
    cos_cpu, sin_cpu = _make_2d_rope(
        head_dim,
        torch.from_numpy(np.concatenate(heights).astype(np.float32)),
        torch.from_numpy(np.concatenate(widths).astype(np.float32)),
    )
    inverse_np = None
    if has_sparse_layers:
        window_order = np.concatenate(window_orders)
        perm_cpu = torch.from_numpy(window_order)
        inverse_np = np.empty_like(window_order)
        inverse_np[window_order] = np.arange(len(window_order))
        pv_cpu = pv_cpu[perm_cpu]
        pos_cpu = pos_cpu[perm_cpu]
        cos_cpu = cos_cpu[perm_cpu]
        sin_cpu = sin_cpu[perm_cpu]
    t_prep = time.perf_counter() - t_start

    t0 = time.perf_counter()
    hidden_states = F.layer_norm(
        F.linear(pv_cpu, state["conv1_weight"], state["conv1_bias"]) + pos_cpu,
        (hidden_size,),
        state["ln_pre_weight"],
        state["ln_pre_bias"],
        state["ln_pre_eps"],
    )
    global_cu = [0, *np.asarray(global_seq_lens, dtype=np.int32).cumsum().tolist()]
    sparse_cu = (
        [0, *np.asarray(sparse_seq_lens, dtype=np.int32).cumsum().tolist()]
        if sparse_seq_lens
        else None
    )
    cos_f32 = cos_cpu.to(torch.float32).unsqueeze(1)
    sin_f32 = sin_cpu.to(torch.float32).unsqueeze(1)
    scale = head_dim**-0.5

    for layer_type, blk in zip(layer_types, state["blocks"]):
        cu_list = global_cu if layer_type == "full_attention" else sparse_cu
        if cu_list is None:
            raise ValueError("MuseGlimmer sparse attention metadata is missing")
        x1 = F.layer_norm(
            hidden_states,
            (hidden_size,),
            blk["ln_1_weight"],
            blk["ln_1_bias"],
            blk["ln_1_eps"],
        )
        qkv = F.linear(x1, blk["qkv_weight"], blk["qkv_bias"]).view(
            orig_patches, 3, num_heads, head_dim
        )
        query, key, value = qkv.unbind(1)
        q1, q2 = query.to(torch.float32).chunk(2, dim=-1)
        k1, k2 = key.to(torch.float32).chunk(2, dim=-1)
        query = torch.cat(
            [q1 * cos_f32 - q2 * sin_f32, q2 * cos_f32 + q1 * sin_f32], dim=-1
        ).to(query.dtype)
        key = torch.cat(
            [k1 * cos_f32 - k2 * sin_f32, k2 * cos_f32 + k1 * sin_f32], dim=-1
        ).to(key.dtype)

        out_chunks: list[torch.Tensor] = []
        for s, e in zip(cu_list[:-1], cu_list[1:]):
            if e <= s:
                continue
            q_s = query[s:e].transpose(0, 1).unsqueeze(0)
            k_s = key[s:e].transpose(0, 1).unsqueeze(0)
            v_s = value[s:e].transpose(0, 1).unsqueeze(0)
            o_s = F.scaled_dot_product_attention(
                q_s, k_s, v_s, is_causal=False, scale=scale
            )
            out_chunks.append(o_s.squeeze(0).transpose(0, 1).reshape(e - s, -1))
        attn_out = F.linear(
            torch.cat(out_chunks, dim=0), blk["o_weight"], blk["o_bias"]
        )
        hidden_states = hidden_states + attn_out

        x2 = F.layer_norm(
            hidden_states,
            (hidden_size,),
            blk["ln_2_weight"],
            blk["ln_2_bias"],
            blk["ln_2_eps"],
        )
        mlp_h = F.linear(x2, blk["c_fc_weight"], blk["c_fc_bias"])
        mlp_out = F.linear(F.gelu(mlp_h), blk["c_proj_weight"], blk["c_proj_bias"])
        hidden_states = hidden_states + mlp_out

    hs_cpu = F.layer_norm(
        hidden_states,
        (hidden_size,),
        state["ln_post_weight"],
        state["ln_post_bias"],
        state["ln_post_eps"],
    )
    t_compute = time.perf_counter() - t0

    t0 = time.perf_counter()
    if inverse_np is not None:
        hs_cpu = hs_cpu[torch.from_numpy(inverse_np)]
    if pool_factor > 1:
        hs_cpu, post_grids = _pool_video_features(hs_cpu, grids, pool_factor)
    else:
        post_grids = list(grids)
    shuffle_cache: dict[tuple[int, int], np.ndarray] = {}
    shuffle_orders: list[np.ndarray] = []
    post_offset = 0
    for gh, gw in post_grids:
        order = shuffle_cache.get((gh, gw))
        if order is None:
            order = _get_pixel_shuffle_order(merge_size, gh, gw)
            shuffle_cache[(gh, gw)] = order
        shuffle_orders.append(post_offset + order)
        post_offset += gh * gw
    factor_sq = merge_size**2
    order_t = torch.from_numpy(np.concatenate(shuffle_orders))
    out_cpu = (
        hs_cpu[order_t]
        .view(-1, factor_sq, hidden_size)
        .permute(0, 2, 1)
        .contiguous()
        .view(-1, hidden_size * factor_sq)
    )
    t_post = time.perf_counter() - t0
    print(
        f"[CPUVisionWorker pid={os.getpid()}] MuseGlimmer vision chunk (CPU): "
        f"patches={orig_patches} total={time.perf_counter() - t_start:.3f}s "
        f"(prep={t_prep:.3f} compute={t_compute:.3f} post={t_post:.3f})",
        file=sys.stderr,
        flush=True,
    )
    return out_cpu


def _encode_pixel_values_cpu(
    state: dict[str, Any],
    pixel_values: torch.Tensor,
    grid_thw_list: list[list[int]],
    pool_factor: int,
) -> list[torch.Tensor]:
    cfg = state["config"]
    max_patches = int(cfg["max_patches_per_chunk"])
    has_sparse_layers = any(
        layer_type != "full_attention" for layer_type in cfg["layer_types"]
    )
    grids = [
        (int(gh), int(gw))
        for ng, gh, gw in grid_thw_list
        for _ in range(int(ng))
    ]
    outputs: list[torch.Tensor] = []
    chunk_grids: list[tuple[int, int]] = []
    chunk_patches = 0
    patch_offset = 0
    for grid in grids:
        g_patches = grid[0] * grid[1]
        if chunk_grids and chunk_patches + g_patches > max_patches:
            outputs.append(
                _forward_chunk_cpu(
                    state,
                    pixel_values[patch_offset : patch_offset + chunk_patches],
                    chunk_grids,
                    pool_factor,
                    has_sparse_layers,
                )
            )
            patch_offset += chunk_patches
            chunk_grids = []
            chunk_patches = 0
        chunk_grids.append(grid)
        chunk_patches += g_patches
    if chunk_grids:
        outputs.append(
            _forward_chunk_cpu(
                state,
                pixel_values[patch_offset : patch_offset + chunk_patches],
                chunk_grids,
                pool_factor,
                has_sparse_layers,
            )
        )
    features = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
    features = F.gelu(
        F.linear(
            F.gelu(
                F.linear(
                    features, state["adapter_fc_weight"], state["adapter_fc_bias"]
                )
            ),
            state["adapter_proj_weight"],
            state["adapter_proj_bias"],
        )
    )
    features = F.linear(features, state["proj_weight"], state["proj_bias"])
    features = F.rms_norm(
        features, (features.shape[-1],), eps=float(cfg["rms_norm_eps"])
    )
    merge_length = (int(cfg["merge_size"]) * pool_factor) ** 2
    split_sizes = [
        (int(ng) * int(gh) * int(gw)) // merge_length
        for ng, gh, gw in grid_thw_list
    ]
    return [t.contiguous() for t in features.split(split_sizes)]


def _worker_main(state_path: str, sock_fd: int, vit_threads: int) -> None:
    _set_pdeathsig()
    # Keep stdout clean; all logs go to stderr.
    sys.stdout = sys.stderr
    torch.set_num_threads(max(1, vit_threads))
    sock = socket.fromfd(sock_fd, socket.AF_UNIX, socket.SOCK_STREAM)
    os.close(sock_fd)
    try:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
    finally:
        try:
            os.unlink(state_path)
        except OSError:
            pass
    _send_frame(sock, b"RDY")
    with torch.inference_mode():
        while True:
            frame = _recv_frame(sock)
            if frame is None:
                break
            try:
                pv_shape, pv_dtype, pv_raw, grid_thw_list, pool_factor = (
                    pickle.loads(frame)
                )
                pv = wire_to_tensor(pv_shape, pv_dtype, pv_raw)
                embs = _encode_pixel_values_cpu(
                    state, pv, grid_thw_list, int(pool_factor)
                )
                resp = pickle.dumps(("ok", [tensor_to_wire(t) for t in embs]))
            except Exception:
                resp = pickle.dumps(("err", traceback.format_exc()))
            _send_frame(sock, resp)
    sock.close()


# ---------------------------------------------------------------------------
# Parent-side extraction & persistent subprocess client
# ---------------------------------------------------------------------------


def extract_muse_glimmer_cpu_vision_state(model: Any) -> dict[str, Any] | None:
    """Extract pure unquantized CPU weights from a CPU-offloaded MuseGlimmer model."""
    ve = getattr(model, "vision_encoder", None)
    va = getattr(model, "vision_adapter", None)
    vp = getattr(model, "vision_projection", None)
    if (
        ve is None
        or va is None
        or vp is None
        or not getattr(model, "_vision_cpu_offloaded", False)
    ):
        return None
    if getattr(ve, "tp_size", 1) != 1:
        return None

    def _lin_wb(mod: Any) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dtype not in _NAME_BY_DTYPE:
            return None
        b = getattr(mod, "bias", None)
        return (
            w.detach().cpu().contiguous(),
            b.detach().cpu().contiguous() if isinstance(b, torch.Tensor) else None,
        )

    conv1_wb = _lin_wb(ve.conv1_linear)
    adapter_fc_wb = _lin_wb(va.c_fc)
    adapter_proj_wb = _lin_wb(va.c_proj)
    proj_wb = _lin_wb(vp)
    if (
        conv1_wb is None
        or adapter_fc_wb is None
        or adapter_proj_wb is None
        or proj_wb is None
    ):
        return None

    blocks: list[dict[str, Any]] = []
    for blk in ve.transformer:
        qkv_wb = _lin_wb(blk.attn.qkv_proj)
        o_wb = _lin_wb(blk.attn.o_proj)
        fc_wb = _lin_wb(blk.mlp.c_fc)
        cproj_wb = _lin_wb(blk.mlp.c_proj)
        if qkv_wb is None or o_wb is None or fc_wb is None or cproj_wb is None:
            return None
        blocks.append(
            {
                "ln_1_weight": blk.ln_1.weight.detach().cpu().contiguous(),
                "ln_1_bias": blk.ln_1.bias.detach().cpu().contiguous(),
                "ln_1_eps": float(blk.ln_1.eps),
                "qkv_weight": qkv_wb[0],
                "qkv_bias": qkv_wb[1],
                "o_weight": o_wb[0],
                "o_bias": o_wb[1],
                "ln_2_weight": blk.ln_2.weight.detach().cpu().contiguous(),
                "ln_2_bias": blk.ln_2.bias.detach().cpu().contiguous(),
                "ln_2_eps": float(blk.ln_2.eps),
                "c_fc_weight": fc_wb[0],
                "c_fc_bias": fc_wb[1],
                "c_proj_weight": cproj_wb[0],
                "c_proj_bias": cproj_wb[1],
            }
        )

    num_heads = int(ve.transformer[0].attn.num_heads)
    return {
        "config": {
            "hidden_size": int(ve.hidden_size),
            "num_heads": num_heads,
            "head_dim": int(ve.head_dim),
            "merge_size": int(ve.merge_size),
            "pos_emb_height": int(ve.pos_emb_height),
            "pos_emb_width": int(ve.pos_emb_width),
            "use_ij_pos_encoding": bool(ve.use_ij_pos_encoding),
            "video_pool_factor": int(ve.video_pool_factor),
            "layer_types": list(ve.layer_types),
            "rms_norm_eps": float(model.text_config.rms_norm_eps),
            "max_patches_per_chunk": 16384,
        },
        "conv1_weight": conv1_wb[0],
        "conv1_bias": conv1_wb[1],
        "positional_embedding_vlm": ve.positional_embedding_vlm.detach()
        .cpu()
        .contiguous(),
        "ln_pre_weight": ve.ln_pre.weight.detach().cpu().contiguous(),
        "ln_pre_bias": ve.ln_pre.bias.detach().cpu().contiguous(),
        "ln_pre_eps": float(ve.ln_pre.eps),
        "blocks": blocks,
        "ln_post_weight": ve.ln_post.weight.detach().cpu().contiguous(),
        "ln_post_bias": ve.ln_post.bias.detach().cpu().contiguous(),
        "ln_post_eps": float(ve.ln_post.eps),
        "adapter_fc_weight": adapter_fc_wb[0],
        "adapter_fc_bias": adapter_fc_wb[1],
        "adapter_proj_weight": adapter_proj_wb[0],
        "adapter_proj_bias": adapter_proj_wb[1],
        "proj_weight": proj_wb[0],
        "proj_bias": proj_wb[1],
    }


class CpuVisionSubprocessClient:
    """Manages the persistent isolated CPU vision subprocess over a Unix socket."""

    def __init__(self, state: dict[str, Any], vit_threads: int) -> None:
        self._io_lock = threading.Lock()
        self.video_pool_factor = int(state["config"]["video_pool_factor"])
        self.vit_threads = vit_threads

        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        fd, state_path = tempfile.mkstemp(
            prefix=f"vllm_cpu_vit_{os.getpid()}_", suffix=".pt", dir=shm_dir
        )
        os.close(fd)
        parent_sock, child_sock = socket.socketpair(
            socket.AF_UNIX, socket.SOCK_STREAM
        )
        try:
            torch.save(state, state_path)
            child_fd = child_sock.fileno()
            self._proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    os.path.abspath(__file__),
                    state_path,
                    str(child_fd),
                    str(vit_threads),
                ],
                pass_fds=(child_fd,),
                close_fds=True,
            )
            child_sock.close()
            parent_sock.settimeout(60.0)
            ready = _recv_frame(parent_sock)
            if ready != b"RDY":
                raise RuntimeError(
                    f"CPU vision subprocess failed handshake (got={ready!r}, "
                    f"rc={self._proc.poll()})"
                )
            parent_sock.settimeout(None)
            self._sock = parent_sock
        except Exception:
            try:
                child_sock.close()
            except Exception:
                pass
            try:
                parent_sock.close()
            except Exception:
                pass
            try:
                os.unlink(state_path)
            except OSError:
                pass
            if getattr(self, "_proc", None) is not None:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            raise

    @property
    def pid(self) -> int:
        return self._proc.pid

    @classmethod
    def try_create(cls, model: Any) -> CpuVisionSubprocessClient | None:
        state = extract_muse_glimmer_cpu_vision_state(model)
        if state is None:
            return None
        vit_threads = int(
            os.environ.get(
                "VLLM_TPU_VISION_CPU_THREADS",
                str(min(22, max(1, (os.cpu_count() or 2) // 2))),
            )
        )
        return cls(state, vit_threads)

    def encode_wire(
        self,
        pv_shape: tuple[int, ...],
        pv_dtype: str,
        pv_raw: bytes,
        grid_thw_list: list[list[int]],
        pool_factor: int,
    ) -> list[tuple[tuple[int, ...], str, bytes]]:
        """Send raw serialized inputs to subprocess; zero PyTorch calls in caller."""
        req_bytes = pickle.dumps(
            (pv_shape, pv_dtype, pv_raw, grid_thw_list, pool_factor)
        )
        with self._io_lock:
            _send_frame(self._sock, req_bytes)
            resp_bytes = _recv_frame(self._sock)
        if resp_bytes is None:
            raise RuntimeError(
                f"CPU vision subprocess exited unexpectedly (rc={self._proc.poll()})"
            )
        status, payload = pickle.loads(resp_bytes)
        if status != "ok":
            raise RuntimeError(f"CPU vision subprocess error:\n{payload}")
        return payload

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=3.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass


if __name__ == "__main__":
    _worker_main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
