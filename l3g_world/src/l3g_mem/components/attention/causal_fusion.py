# Copyright (c) 2026 L3G-World Authors.
# See NOTICE for the retained ZipSplat attribution and license.
"""Chunk-wise attention with recurrent Gaussian-memory key/value caches."""

from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Sequence
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn


def _sdpa_kernel_context(backend: str):
    """Select an SDPA kernel without changing the packed attention path."""
    backend = str(backend).lower()
    if backend == "auto":
        return nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError as error:
        raise RuntimeError(
            f"SDPA backend {backend!r} requires torch.nn.attention.sdpa_kernel"
        ) from error
    choices = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "math": SDPBackend.MATH,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
    }
    if backend not in choices:
        raise ValueError(
            f"sdpa_backend must be one of auto, flash, math, or efficient; got {backend!r}"
        )
    return sdpa_kernel(choices[backend])


def _flash_qkv(
    query: Tensor, keys: Tensor, values: Tensor, backend: str
) -> tuple[Tensor, Tensor, Tensor, torch.dtype]:
    """Cast only SDPA operands when forced Flash receives CUDA float32."""
    output_dtype = query.dtype
    if (
        str(backend).lower() == "flash"
        and query.device.type == "cuda"
        and (query.dtype not in {torch.float16, torch.bfloat16})
    ):
        query = query.to(torch.bfloat16)
        keys = keys.to(torch.bfloat16)
        values = values.to(torch.bfloat16)
    return (query, keys, values, output_dtype)


@dataclass
class CausalFusionKVCache:
    """Projected K/V retained from completed chunks for every fusion layer."""

    cross_keys: tuple[Tensor, ...]
    cross_values: tuple[Tensor, ...]
    self_keys: tuple[Tensor, ...]
    self_values: tuple[Tensor, ...]
    patch_chunk_sizes: tuple[int, ...]
    parent_chunk_sizes: tuple[int, ...]

    @property
    def num_chunks(self) -> int:
        return len(self.parent_chunk_sizes)

    @property
    def num_patch_tokens(self) -> int:
        return sum(self.patch_chunk_sizes)

    @property
    def num_parent_tokens(self) -> int:
        return sum(self.parent_chunk_sizes)

    def detach(self) -> "CausalFusionKVCache":
        return CausalFusionKVCache(
            cross_keys=tuple((x.detach() for x in self.cross_keys)),
            cross_values=tuple((x.detach() for x in self.cross_values)),
            self_keys=tuple((x.detach() for x in self.self_keys)),
            self_values=tuple((x.detach() for x in self.self_values)),
            patch_chunk_sizes=self.patch_chunk_sizes,
            parent_chunk_sizes=self.parent_chunk_sizes,
        )


def _chunk_ids(sizes: Sequence[int], device: torch.device) -> Tensor:
    if not sizes or any((int(size) <= 0 for size in sizes)):
        raise ValueError("all packed chunk sizes must be positive")
    return torch.repeat_interleave(
        torch.arange(len(sizes), device=device),
        torch.as_tensor(tuple((int(size) for size in sizes)), device=device),
    )


def resolve_adaptive_keyframe_views(
    configured: Sequence[int], *, total_views: int
) -> tuple[int, ...]:
    """Resolve fixed nine-view anchors for a shorter variable-view chunk.

    Configured non-negative indices that exist are retained, and the first and
    last current views are always included. Thus the default ``(0, 4, 8)``
    becomes ``(0, 3)`` for four views and remains ``(0, 4, 8)`` for nine.
    """
    total_views = int(total_views)
    if total_views <= 0:
        raise ValueError("total_views must be positive")
    indices = tuple((int(value) for value in configured))
    if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
        raise ValueError("keyframe view indices must be unique and non-negative")
    selected = {0, total_views - 1}
    selected.update((index for index in indices if index < total_views))
    return tuple(sorted(selected))


def block_causal_mask(
    query_chunk_sizes: Sequence[int],
    key_chunk_sizes: Sequence[int],
    *,
    window_chunks: int,
    device: torch.device,
) -> Tensor:
    """Boolean mask where a query sees its own and recent earlier chunks."""
    if len(query_chunk_sizes) != len(key_chunk_sizes):
        raise ValueError("query and key sequences must describe the same chunks")
    if window_chunks <= 0:
        raise ValueError("window_chunks must be positive")
    query_ids = _chunk_ids(query_chunk_sizes, device)
    key_ids = _chunk_ids(key_chunk_sizes, device)
    age = query_ids[:, None] - key_ids[None, :]
    return (age >= 0) & (age < int(window_chunks))


def _gather_queries(tokens: Tensor, indices: Tensor) -> Tensor:
    flat = rearrange(tokens, "B V T D -> B (V T) D")
    return torch.gather(flat, 1, indices.unsqueeze(-1).expand(-1, -1, flat.shape[-1]))


def _split_chunks(tokens: Tensor, sizes: Sequence[int]) -> list[Tensor]:
    return list(tokens.split(tuple((int(size) for size in sizes)), dim=1))


def _cross_project_context(block: nn.Module, context: Tensor) -> tuple[Tensor, Tensor]:
    attn = block.attn
    normalized = block.norm_kv(context)
    (batch, count, _) = normalized.shape
    if attn.separate_kv_proj:
        keys = (
            attn.k_proj(normalized)
            .reshape(batch, count, attn.num_heads, attn.head_dim)
            .transpose(1, 2)
        )
        values = (
            attn.v_proj(normalized)
            .reshape(batch, count, attn.num_heads, attn.head_dim)
            .transpose(1, 2)
        )
    else:
        (keys, values) = (
            attn.kv_proj(normalized)
            .reshape(batch, count, 2, attn.num_heads, attn.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
    return (attn.k_norm(keys), values)


def project_cross_attention_kv(
    block: nn.Module, context: Tensor
) -> tuple[Tensor, Tensor]:
    """Project context once for reuse by a model-specific cross-attention cache."""
    return _cross_project_context(block, context)


def cross_attention_with_projected_kv(
    block: nn.Module,
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    *,
    attn_mask: Tensor | None = None,
    sdpa_backend: str = "auto",
) -> Tensor:
    """Run a complete CA block from already-projected K/V tensors.

    Unlike ``_cross_cached``, this returns the standard residual block output,
    making it suitable for dedicated refiner queries. K/V may combine a
    persistent cache with freshly projected, query-specific local evidence.
    """
    attn = block.attn
    if attn.attn_mode != "softmax" or attn.rope is not None:
        raise NotImplementedError(
            "projected-K/V cross attention requires softmax attention without RoPE"
        )
    (batch, count, width) = queries.shape
    expected = (batch, attn.num_heads, attn.head_dim)
    if (
        keys.ndim != 4
        or values.shape != keys.shape
        or keys.shape[0] != expected[0]
        or (keys.shape[1] != expected[1])
        or (keys.shape[3] != expected[2])
    ):
        raise ValueError("projected cross-attention K/V shape is incompatible")
    query = (
        attn.q_proj(block.norm_q(queries))
        .reshape(batch, count, attn.num_heads, attn.head_dim)
        .transpose(1, 2)
    )
    query = attn.q_norm(query)
    if attn_mask is not None:
        if attn_mask.ndim == 2:
            attn_mask = attn_mask[None, None]
        elif attn_mask.ndim == 3:
            attn_mask = attn_mask[:, None]
        elif attn_mask.ndim != 4:
            raise ValueError("attn_mask must have 2, 3, or 4 dimensions")
    (query, keys, values, output_dtype) = _flash_qkv(query, keys, values, sdpa_backend)
    with _sdpa_kernel_context(sdpa_backend):
        attended = F.scaled_dot_product_attention(
            query,
            keys,
            values,
            attn_mask=attn_mask,
            dropout_p=attn.attn_drop.p if block.training else 0.0,
        )
    attended = attended.to(output_dtype)
    attended = attended.transpose(1, 2).reshape(batch, count, width)
    attended = attn.proj_drop(attn.proj(attended))
    post_attention = queries + block.drop_path1(block.ls1(attended))
    return post_attention + block.drop_path2(
        block.ls2(block.mlp(block.norm2(post_attention)))
    )


def _cross_cached(
    block: nn.Module,
    queries: Tensor,
    context: Tensor,
    past_keys: Tensor | None,
    past_values: Tensor | None,
    *,
    sdpa_backend: str,
) -> tuple[Tensor, Tensor, Tensor]:
    attn = block.attn
    if attn.attn_mode != "softmax" or attn.rope is not None:
        raise NotImplementedError(
            "cached GaussianMemoryBase fusion requires softmax attention without RoPE"
        )
    (batch, count, width) = queries.shape
    q = (
        attn.q_proj(block.norm_q(queries))
        .reshape(batch, count, attn.num_heads, attn.head_dim)
        .transpose(1, 2)
    )
    q = attn.q_norm(q)
    (current_keys, current_values) = _cross_project_context(block, context)
    keys = (
        current_keys
        if past_keys is None
        else torch.cat([past_keys, current_keys], dim=2)
    )
    values = (
        current_values
        if past_values is None
        else torch.cat([past_values, current_values], dim=2)
    )
    (q, keys, values, output_dtype) = _flash_qkv(q, keys, values, sdpa_backend)
    with _sdpa_kernel_context(sdpa_backend):
        attended = F.scaled_dot_product_attention(
            q, keys, values, dropout_p=attn.attn_drop.p if block.training else 0.0
        )
    attended = attended.to(output_dtype)
    attended = attended.transpose(1, 2).reshape(batch, count, width)
    attended = attn.proj_drop(attn.proj(attended))
    attention_delta = block.drop_path1(block.ls1(attended))
    post_attention = queries + attention_delta
    mlp_delta = block.drop_path2(block.ls2(block.mlp(block.norm2(post_attention))))
    return (attention_delta + mlp_delta, current_keys, current_values)


def _self_cached(
    block: nn.Module,
    current: Tensor,
    past_keys: Tensor | None,
    past_values: Tensor | None,
    *,
    sdpa_backend: str,
) -> tuple[Tensor, Tensor, Tensor]:
    attn = block.attn
    if attn.rope is not None:
        raise NotImplementedError(
            "cached GaussianMemoryBase fusion does not support RoPE"
        )
    (batch, count, width) = current.shape
    (q, current_keys, current_values) = (
        attn.qkv(block.norm1(current))
        .reshape(batch, count, 3, attn.num_heads, attn.head_dim)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    q = attn.q_norm(q)
    current_keys = attn.k_norm(current_keys)
    keys = (
        current_keys
        if past_keys is None
        else torch.cat([past_keys, current_keys], dim=2)
    )
    values = (
        current_values
        if past_values is None
        else torch.cat([past_values, current_values], dim=2)
    )
    (q, keys, values, output_dtype) = _flash_qkv(q, keys, values, sdpa_backend)
    with _sdpa_kernel_context(sdpa_backend):
        attended = F.scaled_dot_product_attention(
            q, keys, values, dropout_p=attn.attn_drop.p if block.training else 0.0
        )
    attended = attended.to(output_dtype)
    attended = attended.transpose(1, 2).reshape(batch, count, width)
    attended = attn.proj_drop(attn.proj(attended))
    output = current + block.drop_path1(block.ls1(attended))
    output = output + block.drop_path2(block.ls2(block.mlp(block.norm2(output))))
    return (output, current_keys, current_values)


def self_attention_with_cached_kv(
    block: nn.Module,
    current: Tensor,
    past_keys: Tensor | None,
    past_values: Tensor | None,
    *,
    sdpa_backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor]:
    """Run current queries against immutable cached parent K/V.

    This public narrow wrapper is shared by temporal recurrence and spatial
    retrieval. It returns the current parents' projected K/V so the caller can
    persist them without retaining the token autograd graph.
    """
    return _self_cached(
        block, current, past_keys, past_values, sdpa_backend=sdpa_backend
    )


def _append_trim(
    old: Tensor | None, current: Tensor, old_sizes: Sequence[int], *, keep_chunks: int
) -> Tensor:
    combined = current if old is None else torch.cat([old, current], dim=2)
    combined_sizes = tuple((int(size) for size in old_sizes)) + (int(current.shape[2]),)
    if keep_chunks <= 0:
        return combined[:, :, :0]
    drop_chunks = max(0, len(combined_sizes) - keep_chunks)
    drop_tokens = sum(combined_sizes[:drop_chunks])
    return combined[:, :, drop_tokens:]


def fuse_chunk_step(
    layer_tokens: Sequence[Tensor],
    representative_indices: Tensor,
    cross_blocks: Sequence[nn.Module],
    self_blocks: Sequence[nn.Module],
    *,
    scene_init_layer: int,
    window_chunks: int,
    cache: CausalFusionKVCache | None = None,
    detach_cache: bool = True,
    sdpa_backend: str = "auto",
    post_self_layer: Callable[[int, Tensor], Tensor] | None = None,
    cross_cache_token_indices: Tensor | None = None,
) -> tuple[Tensor, Tensor, CausalFusionKVCache, dict[str, Tensor]]:
    """Fuse one online chunk against cached patch and parent K/V.

    With ``sdpa_backend="flash"`` this is the inference-shaped, mask-free
    FlashAttention path. Keeping the cache attached makes its gradient graph
    equivalent to the packed block-causal path (apart from kernel numerics and
    independently sampled dropout masks). ``post_self_layer`` can interleave a
    model-specific operation after each self-attention stage while preserving
    the released spawner's projected temporal K/V cache. Current queries
    always attend every current patch. ``cross_cache_token_indices`` optionally
    restricts only the current patch K/V persisted for later chunks; parent
    self-attention K/V is never filtered by this argument.
    """
    if window_chunks <= 0:
        raise ValueError("window_chunks must be positive")
    num_layers = len(cross_blocks)
    if len(layer_tokens) != num_layers or len(self_blocks) != num_layers:
        raise ValueError("fusion layer counts differ")
    if cache is not None and (
        len(cache.cross_keys) != num_layers or len(cache.self_keys) != num_layers
    ):
        raise ValueError("cache layer count does not match the fusion network")
    initial = _gather_queries(layer_tokens[scene_init_layer], representative_indices)
    scene_tokens = initial
    current_patch_size = int(layer_tokens[0].shape[1] * layer_tokens[0].shape[2])
    if cross_cache_token_indices is not None:
        if cross_cache_token_indices.ndim != 1 or not len(cross_cache_token_indices):
            raise ValueError("cross_cache_token_indices must be a non-empty vector")
        if (
            int(cross_cache_token_indices.min()) < 0
            or int(cross_cache_token_indices.max()) >= current_patch_size
        ):
            raise ValueError("cross-cache token index is outside current patch tokens")
        if int(torch.unique(cross_cache_token_indices).numel()) != int(
            cross_cache_token_indices.numel()
        ):
            raise ValueError("cross_cache_token_indices must be unique")
        cached_current_patch_size = int(cross_cache_token_indices.numel())
    else:
        cached_current_patch_size = current_patch_size
    current_parent_size = int(representative_indices.shape[1])
    old_patch_sizes = () if cache is None else cache.patch_chunk_sizes
    old_parent_sizes = () if cache is None else cache.parent_chunk_sizes
    keep_chunks = int(window_chunks) - 1
    (new_cross_keys, new_cross_values) = ([], [])
    (new_self_keys, new_self_values) = ([], [])
    stats: dict[str, Tensor] = {}
    for layer, (cross_block, self_block) in enumerate(
        zip(cross_blocks, self_blocks, strict=True)
    ):
        context = rearrange(layer_tokens[layer], "B V T D -> B (V T) D")
        queries = _gather_queries(layer_tokens[layer], representative_indices)
        past_cross_keys = None if cache is None else cache.cross_keys[layer]
        past_cross_values = None if cache is None else cache.cross_values[layer]
        (update, current_cross_keys, current_cross_values) = _cross_cached(
            cross_block,
            queries,
            context,
            past_cross_keys,
            past_cross_values,
            sdpa_backend=sdpa_backend,
        )
        if cross_cache_token_indices is not None:
            cache_indices = cross_cache_token_indices.to(
                device=current_cross_keys.device, dtype=torch.long
            )
            current_cross_keys = current_cross_keys.index_select(2, cache_indices)
            current_cross_values = current_cross_values.index_select(2, cache_indices)
        with torch.no_grad():
            stats[f"ca_{layer}_delta_ratio"] = update.detach().norm(
                dim=-1
            ).mean() / scene_tokens.detach().norm(dim=-1).mean().clamp_min(1e-08)
        scene_tokens = scene_tokens + update
        before_self = scene_tokens
        past_self_keys = None if cache is None else cache.self_keys[layer]
        past_self_values = None if cache is None else cache.self_values[layer]
        (scene_tokens, current_self_keys, current_self_values) = _self_cached(
            self_block,
            scene_tokens,
            past_self_keys,
            past_self_values,
            sdpa_backend=sdpa_backend,
        )
        with torch.no_grad():
            stats[f"sa_{layer}_update_ratio"] = (
                scene_tokens - before_self
            ).detach().norm(dim=-1).mean() / before_self.detach().norm(
                dim=-1
            ).mean().clamp_min(1e-08)
        if post_self_layer is not None:
            scene_tokens = post_self_layer(layer, scene_tokens)
        new_cross_keys.append(
            _append_trim(
                past_cross_keys,
                current_cross_keys,
                old_patch_sizes,
                keep_chunks=keep_chunks,
            )
        )
        new_cross_values.append(
            _append_trim(
                past_cross_values,
                current_cross_values,
                old_patch_sizes,
                keep_chunks=keep_chunks,
            )
        )
        new_self_keys.append(
            _append_trim(
                past_self_keys,
                current_self_keys,
                old_parent_sizes,
                keep_chunks=keep_chunks,
            )
        )
        new_self_values.append(
            _append_trim(
                past_self_values,
                current_self_values,
                old_parent_sizes,
                keep_chunks=keep_chunks,
            )
        )
    patch_sizes = (
        (old_patch_sizes + (cached_current_patch_size,))[-keep_chunks:]
        if keep_chunks
        else ()
    )
    parent_sizes = (
        (old_parent_sizes + (current_parent_size,))[-keep_chunks:]
        if keep_chunks
        else ()
    )
    new_cache = CausalFusionKVCache(
        cross_keys=tuple(new_cross_keys),
        cross_values=tuple(new_cross_values),
        self_keys=tuple(new_self_keys),
        self_values=tuple(new_self_values),
        patch_chunk_sizes=patch_sizes,
        parent_chunk_sizes=parent_sizes,
    )
    if detach_cache:
        new_cache = new_cache.detach()
    return (scene_tokens, initial, new_cache, stats)


__all__ = [
    "CausalFusionKVCache",
    "block_causal_mask",
    "fuse_chunk_step",
    "fuse_packed_chunks",
    "cross_attention_with_projected_kv",
    "project_cross_attention_kv",
    "resolve_adaptive_keyframe_views",
    "self_attention_with_cached_kv",
]
