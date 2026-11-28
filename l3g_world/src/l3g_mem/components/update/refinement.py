# Copyright (c) 2026 L3G-World Authors.
# See NOTICE for the retained ZipSplat attribution and license.
"""Persistent state and Gaussian residual application."""

from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Any
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from splatfactory.gaussians import Gaussians
from l3g_world.src.l3g_mem.components.attention.causal_fusion import (
    CausalFusionKVCache,
    cross_attention_with_projected_kv,
    project_cross_attention_kv,
)
from l3g_world.src.l3g_mem.components.update.causal_memory import CausalMemory


@dataclass
class RefineSelection:
    """Batched renderer-visible parent retrieval."""

    parent_indices: Tensor
    valid_mask: Tensor
    parent_scores: Tensor
    parent_alphas: Tensor
    child_visible: Tensor

    @property
    def parent_count(self) -> int:
        return int(self.parent_indices.shape[1])


@dataclass
class RefinePatchKVCache:
    """Refiner-projected DA3 patch K/V used by the active attention policy."""

    keys: tuple[Tensor, ...]
    values: tuple[Tensor, ...]
    patch_chunk_sizes: tuple[int, ...]

    @property
    def num_chunks(self) -> int:
        return len(self.patch_chunk_sizes)

    @property
    def num_patch_tokens(self) -> int:
        return sum(self.patch_chunk_sizes)

    def detach(self) -> "RefinePatchKVCache":
        return RefinePatchKVCache(
            keys=tuple((value.detach() for value in self.keys)),
            values=tuple((value.detach() for value in self.values)),
            patch_chunk_sizes=self.patch_chunk_sizes,
        )


@dataclass
class ARRefineSpawnState:
    """Dense batched map with exact parent/token/Gaussian correspondence."""

    raw_gaussians: Gaussians
    parent_chunk: Tensor
    parent_tokens: Tensor
    color_tokens: Tensor
    refine_patch_cache: RefinePatchKVCache | None = None
    temporal_cache: CausalFusionKVCache | None = None
    vae_parent_tokens: Tensor | None = None
    vae_features: Tensor | None = None

    @property
    def num_parents(self) -> int:
        return int(self.parent_chunk.shape[1])

    @property
    def num_gaussians(self) -> int:
        return int(self.raw_gaussians.num_gaussians)

    def detach_map(self, *, detach_cache: bool = False) -> "ARRefineSpawnState":
        return replace(
            self,
            raw_gaussians=Gaussians(self.raw_gaussians.data_.detach()),
            parent_tokens=self.parent_tokens.detach(),
            color_tokens=self.color_tokens.detach(),
            vae_parent_tokens=None
            if self.vae_parent_tokens is None
            else self.vae_parent_tokens.detach(),
            vae_features=None
            if self.vae_features is None
            else self.vae_features.detach(),
            refine_patch_cache=self.refine_patch_cache.detach()
            if detach_cache and self.refine_patch_cache is not None
            else self.refine_patch_cache,
            temporal_cache=self.temporal_cache.detach()
            if detach_cache and self.temporal_cache is not None
            else self.temporal_cache,
        )


class MemoryRefinement(CausalMemory):
    """Non-runnable shared implementation for the joint refinement and spawning model."""

    default_conf = {
        "refinement": {
            "enabled": True,
            "max_parents": 256,
            "min_projected_mse": 0.005,
            "visible_alpha_threshold": 0.0001,
            "mse_score_weight": 1.0,
            "alpha_score_weight": 1.0,
            "coverage_score_weight": 0.01,
            "embed_dim": 1536,
            "num_heads": 24,
            "num_blocks": 3,
            "mlp_ratio": 4.0,
            "layer_scale": 0.01,
            "initial_gate_bias": -2.0,
            "token_update_scale": 0.1,
            "max_mean_delta": 0.05,
            "max_log_scale_delta": 0.25,
            "max_quaternion_delta": 0.1,
            "max_opacity_logit_delta": 1.0,
            "max_sh_delta": 0.25,
            "update_invisible_children": False,
        }
    }
    required_data_keys = ["chunks"]

    @staticmethod
    def _gather_parents(values: Tensor, indices: Tensor) -> Tensor:
        """Gather dimension-one parent records using different IDs per batch."""
        if values.ndim < 2 or indices.ndim != 2 or values.shape[0] != indices.shape[0]:
            raise ValueError("parent gather expects values [B,P,...] and indices [B,R]")
        suffix = values.shape[2:]
        gather_index = indices.reshape(indices.shape + (1,) * len(suffix)).expand(
            indices.shape + suffix
        )
        return torch.gather(values, 1, gather_index)

    @staticmethod
    def _scatter_parents(values: Tensor, indices: Tensor, updates: Tensor) -> Tensor:
        """Functional dimension-one scatter preserving the recurrent graph."""
        suffix = values.shape[2:]
        scatter_index = indices.reshape(indices.shape + (1,) * len(suffix)).expand(
            indices.shape + suffix
        )
        return values.scatter(1, scatter_index, updates)

    def _refine_attention_blocks(self) -> tuple[nn.Module, ...]:
        raise NotImplementedError

    def _refine_cache_layer_indices(self) -> tuple[int, ...]:
        raise NotImplementedError

    def _project_refine_patch_context(self, patches: Tensor) -> Tensor:
        raise NotImplementedError

    def _append_refine_patch_cache(
        self,
        layer_tokens: list[Tensor],
        previous: RefinePatchKVCache | None,
        *,
        detach: bool,
    ) -> RefinePatchKVCache:
        """Append every current full patch grid to the refiner's projected K/V."""
        blocks = self._refine_attention_blocks()
        layer_indices = self._refine_cache_layer_indices()
        if len(blocks) != len(layer_indices):
            raise RuntimeError("refiner block/cache-level count differs")
        if previous is not None and len(previous.keys) != len(blocks):
            raise RuntimeError("refiner patch cache does not match its CA stack")
        (keys, values) = ([], [])
        patch_count = None
        for block_index, (block, layer_index) in enumerate(
            zip(blocks, layer_indices, strict=True)
        ):
            context = rearrange(layer_tokens[layer_index], "B V T D -> B (V T) D")
            context = self._project_refine_patch_context(context)
            (current_keys, current_values) = project_cross_attention_kv(block, context)
            if previous is not None:
                current_keys = torch.cat(
                    [previous.keys[block_index], current_keys], dim=2
                )
                current_values = torch.cat(
                    [previous.values[block_index], current_values], dim=2
                )
            keys.append(current_keys)
            values.append(current_values)
            patch_count = int(context.shape[1])
        cache = RefinePatchKVCache(
            keys=tuple(keys),
            values=tuple(values),
            patch_chunk_sizes=(() if previous is None else previous.patch_chunk_sizes)
            + (int(patch_count),),
        )
        return cache.detach() if detach else cache

    def _build_refine_patch_caches(
        self,
        layer_tokens: list[Tensor],
        previous: RefinePatchKVCache | None,
        *,
        detach: bool,
    ) -> tuple[RefinePatchKVCache, RefinePatchKVCache | None]:
        """Build the active-attention and recurrent refiner patch caches.

        Joint token processing uses the same full cache for both roles. Variants may
        expose all current views to attention while persisting only selected
        keyframes for later chunks.
        """
        cache = self._append_refine_patch_cache(layer_tokens, previous, detach=detach)
        return (cache, cache)

    def _refine_cross_with_patch_cache(
        self,
        block: nn.Module,
        block_index: int,
        queries: Tensor,
        cache: RefinePatchKVCache,
        *,
        sdpa_backend: str,
    ) -> Tensor:
        """Attend the shared full previous-plus-current DA3 patch cache."""
        if cache is None or block_index >= len(cache.keys):
            raise RuntimeError("refiner full-patch K/V cache is unavailable")
        return cross_attention_with_projected_kv(
            block,
            queries,
            cache.keys[block_index],
            cache.values[block_index],
            sdpa_backend=sdpa_backend,
        )

    def _apply_gaussian_residual(
        self, old: Tensor, raw_delta: Tensor, gate: Tensor
    ) -> Tensor:
        """Apply bounded residuals in each Gaussian parameter's natural space."""
        refine = self.conf.refinement
        bounded = raw_delta.tanh()
        means = old[..., 0:3] + gate * float(refine.max_mean_delta) * bounded[..., 0:3]
        scales = old[..., 3:6] * torch.exp(
            gate * float(refine.max_log_scale_delta) * bounded[..., 3:6]
        )
        scales = scales.clamp(1e-06, 15.0)
        quaternions = F.normalize(
            old[..., 6:10]
            + gate * float(refine.max_quaternion_delta) * bounded[..., 6:10],
            dim=-1,
        )
        opacity = old[..., 10:11].clamp(1e-06, 1 - 1e-06)
        opacity = torch.sigmoid(
            torch.logit(opacity)
            + gate * float(refine.max_opacity_logit_delta) * bounded[..., 10:11]
        )
        sh = old[..., 11:] + gate * float(refine.max_sh_delta) * bounded[..., 11:]
        return torch.cat([means, scales, quaternions, opacity, sh], dim=-1)

    def _finish_refine_spawn_step(
        self,
        encoded: dict[str, Any],
        local_scene_tokens: Tensor,
        causal_scene_tokens: Tensor,
        state: ARRefineSpawnState | None,
        *,
        chunk_index: int,
        render_data: dict[str, Any],
        temporal_cache: CausalFusionKVCache | None,
        refine_patch_cache: RefinePatchKVCache | None,
        refine_stats: dict[str, Tensor],
        selection: RefineSelection | None,
    ) -> tuple[dict[str, Any], ARRefineSpawnState]:
        (decoded, current_color) = self._decode_chunk(encoded, causal_scene_tokens)
        (batch, parent_count) = causal_scene_tokens.shape[:2]
        parent_chunk = torch.full(
            (batch, parent_count),
            int(chunk_index),
            dtype=torch.long,
            device=causal_scene_tokens.device,
        )
        if state is None:
            new_state = ARRefineSpawnState(
                raw_gaussians=decoded,
                parent_chunk=parent_chunk,
                parent_tokens=causal_scene_tokens,
                color_tokens=current_color,
                refine_patch_cache=refine_patch_cache,
                temporal_cache=temporal_cache,
            )
        else:
            new_state = ARRefineSpawnState(
                raw_gaussians=Gaussians(
                    torch.cat([state.raw_gaussians.data_, decoded.data_], dim=1)
                ),
                parent_chunk=torch.cat([state.parent_chunk, parent_chunk], dim=1),
                parent_tokens=torch.cat(
                    [state.parent_tokens, causal_scene_tokens], dim=1
                ),
                color_tokens=torch.cat([state.color_tokens, current_color], dim=1),
                refine_patch_cache=refine_patch_cache,
                temporal_cache=temporal_cache,
            )
        recurrent_state = (
            new_state.detach_map(detach_cache=False) if bool(True) else new_state
        )
        with torch.autocast("cuda", enabled=False):
            result = self._render_state(new_state, render_data)
        result |= {
            "new_raw_gaussians": decoded,
            "local_scene_tokens": local_scene_tokens,
            "scene_tokens": causal_scene_tokens,
            "color_tokens": current_color,
            "parent_chunk": new_state.parent_chunk,
            "nearest_idx": encoded["nearest_idx"],
            "assignments": encoded["assignments"],
            "block_stats": encoded["block_stats"],
            "ar_state": recurrent_state,
            "num_new_parents": torch.full(
                (batch,), parent_count, device=causal_scene_tokens.device
            ),
            "num_global_parents": torch.full(
                (batch,), new_state.num_parents, device=causal_scene_tokens.device
            ),
            **refine_stats,
        }
        if selection is not None:
            result["refined_parent_indices"] = selection.parent_indices
        if "spawn_candidate_indices" in encoded:
            result |= {
                "spawn_candidate_indices": encoded["spawn_candidate_indices"],
                "num_spawn_candidates": torch.full(
                    (batch,),
                    encoded["spawn_candidate_indices"].shape[1],
                    device=causal_scene_tokens.device,
                    dtype=torch.long,
                ),
                "num_spawn_eligible": encoded["spawn_eligible_counts"],
                "num_spawn_low_alpha": encoded["spawn_low_alpha_counts"],
                "num_spawn_high_mse": encoded["spawn_high_mse_counts"],
                "num_spawn_alpha_mse_intersection": encoded[
                    "spawn_intersection_counts"
                ],
                "spawn_candidate_fraction": encoded["spawn_candidate_fraction"],
                "spawn_no_visible": encoded["spawn_no_visible"].float(),
                "adaptive_parent_count": torch.full(
                    (batch,),
                    int(encoded["adaptive_parent_count"]),
                    device=causal_scene_tokens.device,
                    dtype=torch.long,
                ),
            }
        return (result, recurrent_state)
