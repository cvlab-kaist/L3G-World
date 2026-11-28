# Copyright (c) 2026 L3G-World Authors.
# See NOTICE for the retained ZipSplat attribution and license.
"""Causal Gaussian memory, adaptive spawning, and persistent state."""

from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Any
import torch
from einops import rearrange
from torch import Tensor
from splatfactory.gaussians import Gaussians
from l3g_world.src.l3g_mem.components.update.adaptive_spawn import (
    AdaptiveSpawnSelection,
    select_adaptive_spawn_candidates,
)
from l3g_world.src.l3g_mem.components.attention.causal_fusion import (
    CausalFusionKVCache,
    resolve_adaptive_keyframe_views,
)
from l3g_world.src.l3g_mem.components.geometry.base import GaussianMemoryBase


@dataclass
class ARGaussianState:
    """Temporal accumulated map with exact parent/child correspondence."""

    raw_gaussians: Gaussians
    parent_chunk: Tensor
    temporal_cache: CausalFusionKVCache | None = None

    @property
    def num_parents(self) -> int:
        return int(self.parent_chunk.shape[1])

    @property
    def num_gaussians(self) -> int:
        return int(self.raw_gaussians.num_gaussians)

    def detach_map(self, *, detach_cache: bool = False) -> "ARGaussianState":
        return replace(
            self,
            raw_gaussians=Gaussians(self.raw_gaussians.data_.detach()),
            parent_chunk=self.parent_chunk,
            temporal_cache=self.temporal_cache.detach()
            if detach_cache and self.temporal_cache is not None
            else self.temporal_cache,
        )


class CausalMemory(GaussianMemoryBase):
    """GaussianMemoryBase whose released geometry fusion is chunk causal."""

    default_conf = {
        "temporal_window_chunks": 5,
        "spawner_cross_attention_cache_view_indices": None,
        "online_attention_backend": "flash",
        "always_use_camera_priors": True,
        "adaptive_spawn": {
            "enabled": True,
            "low_alpha_threshold": 0.5,
            "high_mse_threshold": 0.02,
            "visible_alpha_threshold": 0.0001,
            "min_candidate_ratio": 0.036467236467236465,
            "max_candidate_ratio": 0.5834757834757834,
            "min_gaussians": 1024,
            "max_gaussians": 6144,
            "batch_reduction": "max",
        },
    }
    required_data_keys = ["context"]

    def _init(self, conf):
        if int(conf.gaussians_per_prototype) != 32:
            raise ValueError("L3G-Mem requires 32 Gaussians per parent token")
        super()._init(conf)
        if int(conf.temporal_window_chunks) <= 0:
            raise ValueError("temporal_window_chunks must be positive")
        indices = conf.spawner_cross_attention_cache_view_indices
        if indices is not None:
            indices = tuple((int(value) for value in indices))
            if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
                raise ValueError("Cached view indices must be unique and non-negative")
        self.eval_query_count_override = int(conf.adaptive_spawn.max_gaussians) // int(
            conf.gaussians_per_prototype
        )
        self.query_count_override = self.eval_query_count_override
        self._validate_adaptive_spawn_conf()

    @property
    def current_gaussians_per_chunk(self) -> int:
        """Maximum new Gaussians per update."""
        return self.eval_query_count_override * int(self.conf.gaussians_per_prototype)

    def _validate_adaptive_spawn_conf(self) -> None:
        adaptive = self.conf.adaptive_spawn
        gaussians_per_parent = int(self.conf.gaussians_per_prototype)
        for name in ("min_gaussians", "max_gaussians"):
            value = int(adaptive[name])
            if value <= 0 or value % gaussians_per_parent:
                raise ValueError(
                    f"adaptive_spawn.{name} must be a positive multiple of {gaussians_per_parent}"
                )
        if int(adaptive.max_gaussians) < int(adaptive.min_gaussians):
            raise ValueError("adaptive_spawn max_gaussians must be >= min_gaussians")
        if (
            not 0
            < float(adaptive.min_candidate_ratio)
            < float(adaptive.max_candidate_ratio)
            <= 1
        ):
            raise ValueError(
                "adaptive_spawn candidate ratios require 0 < min < max <= 1"
            )
        if not 0 < float(adaptive.low_alpha_threshold) <= 1:
            raise ValueError("adaptive_spawn.low_alpha_threshold must be in (0,1]")
        if (
            float(adaptive.high_mse_threshold) <= 0
            or float(adaptive.visible_alpha_threshold) < 0
        ):
            raise ValueError("adaptive_spawn MSE/visibility thresholds are invalid")
        if str(adaptive.batch_reduction) not in {"max", "mean", "min"}:
            raise ValueError("adaptive_spawn.batch_reduction must be max, mean, or min")

    def _adaptive_spawn_selection(
        self, chunk_data: dict[str, Any], state: ARGaussianState | None
    ) -> AdaptiveSpawnSelection | None:
        """Render the detached prefix into current context views and select patches."""
        if not bool(self.conf.adaptive_spawn.enabled):
            return None
        context = chunk_data["context"]
        target_rgb = context["image"]
        if state is None or state.num_gaussians == 0:
            rendered_rgb = torch.zeros_like(target_rgb)
            alphas = target_rgb.new_zeros(
                target_rgb.shape[:2] + (1,) + target_rgb.shape[-2:]
            )
            has_previous = False
        else:
            with (
                torch.no_grad(),
                torch.autocast(device_type=target_rgb.device.type, enabled=False),
            ):
                rendered = state.raw_gaussians.render_view(
                    context["camera"], context["pose"], rendering_mode="RGB"
                )
            rendered_rgb = rendered["rendering"].detach()
            alphas = rendered["alphas"].detach()
            has_previous = True
        adaptive = self.conf.adaptive_spawn
        parent_cap = int(self.eval_query_count_override)
        return select_adaptive_spawn_candidates(
            rendered_rgb,
            alphas,
            target_rgb,
            patch_size=int(self.patch_size),
            has_previous_gaussians=has_previous,
            low_alpha_threshold=float(adaptive.low_alpha_threshold),
            high_mse_threshold=float(adaptive.high_mse_threshold),
            visible_alpha_threshold=float(adaptive.visible_alpha_threshold),
            min_candidate_ratio=float(adaptive.min_candidate_ratio),
            max_candidate_ratio=float(adaptive.max_candidate_ratio),
            min_gaussians=int(adaptive.min_gaussians),
            max_gaussians=int(adaptive.max_gaussians),
            gaussians_per_parent=int(self.conf.gaussians_per_prototype),
            batch_reduction=str(adaptive.batch_reduction),
            parent_cap=parent_cap,
            selection_mode=str(adaptive.get("selection_mode", "score_sum")),
        )

    def _backbone_features(self, data):
        """Encode this chunk independently, with calibrated priors by default."""
        if not self.conf.always_use_camera_priors:
            return super()._backbone_features(data)
        context = data["context"]
        if "pose" not in context or "camera" not in context:
            raise KeyError("AR requires GT camera and pose priors for every chunk")
        backbone_data = {
            "image": context["image"],
            "use_priors": True,
            "pose": context["pose"].Rt,
            "camera": context["camera"].K,
        }
        tokens = self.backbone(backbone_data)["feats"]
        return [tokens_at_layer[0] for tokens_at_layer in tokens[::-1]]

    def _encode_chunk(
        self,
        data: dict[str, Any],
        candidate_indices: Tensor | None = None,
        query_count_override: int | None = None,
        spawn_selection: AdaptiveSpawnSelection | None = None,
        layer_tokens: list[Tensor] | None = None,
        color_tokens_by_view: Tensor | None = None,
    ) -> dict[str, Any]:
        images = data["context"]["image"]
        (batch_size, views) = images.shape[:2]
        if layer_tokens is None:
            features = self._backbone_features(data)
            layer_tokens = self._prepare(features)
        (nearest_idx, assignments) = self._cluster(
            layer_tokens, candidate_indices, query_count_override=query_count_override
        )
        init_tokens = rearrange(
            layer_tokens[self.conf.scene_init_layer], "B V T D -> B (V T) D"
        )
        local_scene_tokens = torch.gather(
            init_tokens, 1, nearest_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        )
        block_stats: dict[str, Tensor] = {}
        color_features = None
        if self.conf.with_color_skip and self.color_embed is not None:
            if color_tokens_by_view is None:
                color_tokens_by_view = self._encode_color_tokens(images)
            expected_prefix = (batch_size, views)
            if (
                color_tokens_by_view.ndim != 4
                or color_tokens_by_view.shape[:2] != expected_prefix
            ):
                raise ValueError(
                    "color_tokens_by_view must be [B,V,T,D] matching context images"
                )
            color_tokens = rearrange(color_tokens_by_view, "B V T D -> B (V T) D")
            color_width = color_tokens.shape[-1]
            color_queries = torch.gather(
                color_tokens, 1, nearest_idx.unsqueeze(-1).expand(-1, -1, color_width)
            )
            color_features = self.color_cross_attention(color_queries, color_tokens)
            with torch.no_grad():
                block_stats["color_ca_delta_ratio"] = (
                    color_features - color_queries
                ).detach().norm(dim=-1).mean() / color_queries.detach().norm(
                    dim=-1
                ).mean().clamp(min=1e-08)
        encoded = {
            "layer_tokens": layer_tokens,
            "nearest_idx": nearest_idx,
            "assignments": assignments,
            "local_scene_tokens": local_scene_tokens,
            "color_features": color_features,
            "attention": None,
            "block_stats": block_stats,
        }
        if spawn_selection is not None:
            encoded |= {
                "spawn_candidate_indices": spawn_selection.candidate_indices,
                "spawn_eligible_counts": spawn_selection.eligible_counts,
                "spawn_low_alpha_counts": spawn_selection.low_alpha_counts,
                "spawn_high_mse_counts": spawn_selection.high_mse_counts,
                "spawn_intersection_counts": spawn_selection.intersection_counts,
                "spawn_candidate_fraction": spawn_selection.candidate_fraction,
                "spawn_no_visible": spawn_selection.no_visible_gaussians,
                "adaptive_parent_count": spawn_selection.parent_count,
            }
        return encoded

    def _encode_color_tokens(self, images: Tensor) -> Tensor:
        """Patch-encode RGB once and retain the image/view token layout."""
        if not self.conf.with_color_skip or self.color_embed is None:
            raise RuntimeError("RGB token encoding requires with_color_skip=true")
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("images must be [B,V,3,H,W]")
        (batch_size, views) = images.shape[:2]
        flattened = rearrange(images, "B V C H W -> (B V) C H W")
        color_tokens = self.color_embed(flattened)
        return rearrange(color_tokens, "(B V) T D -> B V T D", B=batch_size, V=views)

    def _spawner_cross_cache_token_indices(
        self, layer_tokens: list[Tensor]
    ) -> Tensor | None:
        """Return flattened current-patch indices retained for future CA."""
        configured = self.conf.get("spawner_cross_attention_cache_view_indices", None)
        if configured is None:
            return None
        first = layer_tokens[0]
        if first.ndim != 4:
            raise ValueError("spawner layer tokens must be [B,V,T,D]")
        (views, tokens_per_view) = (int(first.shape[1]), int(first.shape[2]))
        if any(
            (
                layer.ndim != 4
                or int(layer.shape[1]) != views
                or int(layer.shape[2]) != tokens_per_view
                for layer in layer_tokens
            )
        ):
            raise ValueError(
                "all spawner layers must share view and patch-token dimensions"
            )
        keyframe_views = resolve_adaptive_keyframe_views(configured, total_views=views)
        return torch.cat(
            [
                torch.arange(
                    view * tokens_per_view,
                    (view + 1) * tokens_per_view,
                    device=first.device,
                    dtype=torch.long,
                )
                for view in keyframe_views
            ]
        )

    @staticmethod
    def _chunk_data_view(data: dict[str, Any], chunk: dict[str, Any]) -> dict[str, Any]:
        view = {key: value for (key, value) in data.items() if key != "chunks"}
        view.update(chunk)
        return view

    def _render_state(
        self, state: ARGaussianState, data: dict[str, Any]
    ) -> dict[str, Any]:
        rendered = self.gaussian_head._render_results(state.raw_gaussians, data)
        return rendered | {
            "gaussians": state.raw_gaussians,
            "raw_gaussians": state.raw_gaussians,
        }

    def _decode_chunk(
        self, encoded: dict[str, Any], causal_scene_tokens: Tensor
    ) -> tuple[Gaussians, Tensor]:
        """Decode one causal token chunk while preserving GaussianMemoryBase's 1:32 head."""
        color_features = encoded["color_features"]
        final_tokens = (
            torch.cat([causal_scene_tokens, color_features], dim=-1)
            if color_features is not None
            else causal_scene_tokens
        )
        with torch.autocast("cuda", enabled=False):
            decoded = self.gaussian_head.decode(final_tokens.float())
        current_color = (
            color_features
            if color_features is not None
            else causal_scene_tokens.new_zeros(
                causal_scene_tokens.shape[0], causal_scene_tokens.shape[1], 0
            )
        )
        return (decoded, current_color)

    def _finish_step(
        self,
        encoded: dict[str, Any],
        local_scene_tokens: Tensor,
        causal_scene_tokens: Tensor,
        state: ARGaussianState | None,
        *,
        chunk_index: int,
        render_data: dict[str, Any],
        temporal_cache: CausalFusionKVCache | None,
    ) -> tuple[dict[str, Any], ARGaussianState]:
        (decoded, current_color) = self._decode_chunk(encoded, causal_scene_tokens)
        (batch_size, parent_count) = causal_scene_tokens.shape[:2]
        parent_chunk = torch.full(
            (batch_size, parent_count),
            int(chunk_index),
            dtype=torch.long,
            device=causal_scene_tokens.device,
        )
        if state is None:
            new_state = ARGaussianState(
                raw_gaussians=decoded,
                parent_chunk=parent_chunk,
                temporal_cache=temporal_cache,
            )
        else:
            new_state = ARGaussianState(
                raw_gaussians=Gaussians(
                    torch.cat([state.raw_gaussians.data_, decoded.data_], dim=1)
                ),
                parent_chunk=torch.cat([state.parent_chunk, parent_chunk], dim=1),
                temporal_cache=temporal_cache,
            )
        recurrent_state = new_state.detach_map(detach_cache=False)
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
                (batch_size,), parent_count, device=causal_scene_tokens.device
            ),
            "num_global_parents": torch.full(
                (batch_size,), new_state.num_parents, device=causal_scene_tokens.device
            ),
        }
        if "spawn_candidate_indices" in encoded:
            result |= {
                "spawn_candidate_indices": encoded["spawn_candidate_indices"],
                "num_spawn_candidates": torch.full(
                    (batch_size,),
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
                    (batch_size,),
                    int(encoded["adaptive_parent_count"]),
                    device=causal_scene_tokens.device,
                    dtype=torch.long,
                ),
            }
        return (result, recurrent_state)


__main_model__ = CausalMemory
