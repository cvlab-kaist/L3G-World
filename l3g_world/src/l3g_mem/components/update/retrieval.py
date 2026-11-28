# Copyright (c) 2026 L3G-World Authors.
# See NOTICE for the retained ZipSplat attribution and license.
"""Footprint-aware Gaussian retrieval using visibility and reconstruction error."""

from __future__ import annotations
from typing import Any
import torch
from torch import Tensor
from l3g_world.src.l3g_mem.components.attention.causal_fusion import (
    resolve_adaptive_keyframe_views,
)
from l3g_world.src.l3g_mem.components.update.refinement import (
    ARRefineSpawnState,
    RefinePatchKVCache,
    RefineSelection,
)
from l3g_world.src.l3g_mem.components.attention.joint_processing import (
    JointTokenProcessing,
)


class SpatialMemoryRefinement(JointTokenProcessing):
    """Footprint/depth-routed joint token processing with current-only refiner patch context."""

    default_conf = {
        "temporal_window_chunks": 4,
        "spawner_cross_attention_cache_view_indices": [0, 4, 8],
        "refinement": {
            "footprint_sample_sigmas": [1.5, 3.0],
            "footprint_child_chunk_size": 16384,
            "footprint_error_reduction": "max",
            "footprint_retrieval_view_indices": [0, 4, 8],
            "depth_visibility_absolute_tolerance": 0.05,
            "depth_visibility_relative_tolerance": 0.05,
            "depth_score_weight": 0.0,
        },
        "adaptive_spawn": {"selection_mode": "union_balanced"},
    }
    _footprint_info_keys = ("radii", "means2d", "depths", "conics", "opacities")

    def _init(self, conf) -> None:
        super()._init(conf)
        refine = conf.refinement
        sigmas = tuple((float(value) for value in refine.footprint_sample_sigmas))
        if not sigmas or any((value <= 0 for value in sigmas)):
            raise ValueError("footprint_sample_sigmas must contain positive values")
        if int(refine.footprint_child_chunk_size) <= 0:
            raise ValueError("footprint_child_chunk_size must be positive")
        if str(refine.footprint_error_reduction) not in {"max", "weighted_mean"}:
            raise ValueError("footprint_error_reduction must be max or weighted_mean")
        for name in ("footprint_retrieval_view_indices",):
            indices = tuple((int(value) for value in refine[name]))
            if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
                raise ValueError(
                    f"refinement.{name} must be unique non-negative indices"
                )
        if (
            float(refine.depth_visibility_absolute_tolerance) < 0
            or float(refine.depth_visibility_relative_tolerance) < 0
        ):
            raise ValueError("footprint depth tolerances cannot be negative")
        if float(refine.depth_score_weight) < 0:
            raise ValueError("refinement.depth_score_weight cannot be negative")
        if str(conf.adaptive_spawn.selection_mode) != "union_balanced":
            raise ValueError(
                "L3G-Mem requires adaptive_spawn.selection_mode=union_balanced"
            )

    def _render_prefix(
        self, state: ARRefineSpawnState, chunk_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Render RGB, expected depth, and fixed-size projection metadata once."""
        context = chunk_data["context"]
        target_rgb = context["image"]
        with (
            torch.no_grad(),
            torch.autocast(device_type=target_rgb.device.type, enabled=False),
        ):
            result = state.raw_gaussians.render_view(
                context["camera"],
                context["pose"],
                rendering_mode="RGB+ED",
                batched_info_keys=self._footprint_info_keys,
            )
        if result["rendering"].shape[2] != 4:
            raise RuntimeError("RGB+ED prefix render did not return four channels")
        result["expected_depth"] = result["rendering"][:, :, 3:4]
        result["rendering"] = result["rendering"][:, :, :3]
        return result

    @staticmethod
    def _view_indices(
        configured: Any, *, total_views: int, device: torch.device, name: str
    ) -> Tensor:
        try:
            resolved = resolve_adaptive_keyframe_views(
                configured, total_views=total_views
            )
        except ValueError as error:
            raise ValueError(f"refinement.{name}: {error}") from error
        indices = torch.as_tensor(resolved, dtype=torch.long, device=device)
        return indices

    def _build_refine_patch_caches(
        self,
        layer_tokens: list[Tensor],
        previous: RefinePatchKVCache | None,
        *,
        detach: bool,
    ) -> tuple[RefinePatchKVCache, None]:
        """Project all current DA3 patches for CA and retain no history."""
        del previous, detach
        active = super()._append_refine_patch_cache(
            layer_tokens, previous=None, detach=False
        )
        return (active, None)

    @staticmethod
    def _gather_pixels(pixel_map: Tensor, x: Tensor, y: Tensor) -> Tensor:
        """Gather [B,V,H,W] maps at [B,V,N,K] integer coordinates."""
        (height, width) = pixel_map.shape[-2:]
        index = y.clamp(0, height - 1) * width + x.clamp(0, width - 1)
        expanded = pixel_map.flatten(2).unsqueeze(2).expand(-1, -1, index.shape[2], -1)
        return torch.gather(expanded, 3, index.long())

    @torch.no_grad()
    def _footprint_child_evidence(
        self, prefix_render: dict[str, Any], target_rgb: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample actual projected ellipses with approximate depth visibility.

        Returns child visibility, RGB error, local opacity contribution, and
        rendered-depth agreement as [B,V,N] tensors. Work is chunked along N,
        so peak scratch memory is O(B*V*chunk_size*num_samples), not O(N*H*W).
        """
        info = prefix_render.get("info", {})
        missing = [name for name in self._footprint_info_keys if name not in info]
        if missing:
            raise RuntimeError(
                "footprint retrieval requires renderer info: " + ", ".join(missing)
            )
        if "expected_depth" not in prefix_render:
            raise RuntimeError("footprint retrieval requires rendered expected depth")
        retrieval_views = self._view_indices(
            self.conf.refinement.footprint_retrieval_view_indices,
            total_views=int(target_rgb.shape[1]),
            device=target_rgb.device,
            name="footprint_retrieval_view_indices",
        )
        target_rgb = target_rgb.index_select(1, retrieval_views)
        rendered_rgb = (
            prefix_render["rendering"]
            .detach()
            .index_select(1, retrieval_views)
            .float()
            .clamp(0, 1)
        )
        mse_map = (rendered_rgb - target_rgb.detach().float()).square().mean(dim=2)
        alpha_map = (
            prefix_render["alphas"]
            .detach()
            .index_select(1, retrieval_views)
            .float()[:, :, 0]
        )
        expected_depth = (
            prefix_render["expected_depth"]
            .detach()
            .index_select(1, retrieval_views)
            .float()[:, :, 0]
        )
        means2d = info["means2d"].detach().index_select(1, retrieval_views).float()
        conics = info["conics"].detach().index_select(1, retrieval_views).float()
        radii = info["radii"].detach().index_select(1, retrieval_views).float()
        depths = info["depths"].detach().index_select(1, retrieval_views).float()
        opacities = info["opacities"].detach().index_select(1, retrieval_views).float()
        (batch, views, children) = radii.shape
        if means2d.shape != (batch, views, children, 2):
            raise RuntimeError("renderer means2d shape is incompatible")
        if conics.shape != (batch, views, children, 3):
            raise RuntimeError("renderer conic shape is incompatible")
        if depths.shape != radii.shape or opacities.shape != radii.shape:
            raise RuntimeError("renderer depth/opacity shape is incompatible")
        (height, width) = target_rgb.shape[-2:]
        sigmas = tuple(
            (float(value) for value in self.conf.refinement.footprint_sample_sigmas)
        )
        chunk_size = int(self.conf.refinement.footprint_child_chunk_size)
        alpha_threshold = float(self.conf.refinement.visible_alpha_threshold)
        absolute_tolerance = float(
            self.conf.refinement.depth_visibility_absolute_tolerance
        )
        relative_tolerance = float(
            self.conf.refinement.depth_visibility_relative_tolerance
        )
        (child_visibility, child_errors, child_alphas, child_depth_scores) = (
            [],
            [],
            [],
            [],
        )
        for start in range(0, children, chunk_size):
            end = min(children, start + chunk_size)
            mean = means2d[:, :, start:end]
            conic = conics[:, :, start:end]
            radius = radii[:, :, start:end]
            depth = depths[:, :, start:end]
            opacity = opacities[:, :, start:end]
            (a, b, c) = conic.unbind(dim=-1)
            discriminant = ((a - c).square() + 4.0 * b.square()).clamp_min(0).sqrt()
            lambda_high = ((a + c + discriminant) * 0.5).clamp_min(1e-08)
            lambda_low = ((a + c - discriminant) * 0.5).clamp_min(1e-08)
            angle = 0.5 * torch.atan2(2.0 * b, a - c)
            (cos_angle, sin_angle) = (angle.cos(), angle.sin())
            high_direction = torch.stack([cos_angle, sin_angle], dim=-1)
            low_direction = torch.stack([-sin_angle, cos_angle], dim=-1)
            high_axis = high_direction / lambda_high.sqrt()[..., None]
            low_axis = low_direction / lambda_low.sqrt()[..., None]
            offsets = [torch.zeros_like(mean)]
            for sigma in sigmas:
                offsets.extend(
                    [
                        sigma * high_axis,
                        -sigma * high_axis,
                        sigma * low_axis,
                        -sigma * low_axis,
                    ]
                )
            sample_points = mean[..., None, :] + torch.stack(offsets, dim=-2)
            x = sample_points[..., 0].floor().long()
            y = sample_points[..., 1].floor().long()
            in_frame = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            pixel_centers = torch.stack([x.float() + 0.5, y.float() + 0.5], dim=-1)
            delta = mean[..., None, :] - pixel_centers
            power = (
                0.5
                * (
                    a[..., None] * delta[..., 0].square()
                    + c[..., None] * delta[..., 1].square()
                )
                + b[..., None] * delta[..., 0] * delta[..., 1]
            )
            local_alpha = (opacity[..., None] * torch.exp(-power)).clamp(max=0.999)
            projected = (radius > 0) & (depth > 0.0001)
            contributes = (power >= 0) & (local_alpha >= 1.0 / 255.0)
            sampled_error = self._gather_pixels(mse_map, x, y)
            sampled_alpha = self._gather_pixels(alpha_map, x, y)
            sampled_depth = self._gather_pixels(expected_depth, x, y)
            depth_tolerance = (
                absolute_tolerance + relative_tolerance * sampled_depth.abs()
            )
            depth_visible = (sampled_depth > 0) & (
                depth[..., None] <= sampled_depth + depth_tolerance
            )
            visible = (
                projected[..., None]
                & in_frame
                & contributes
                & (sampled_alpha >= alpha_threshold)
                & depth_visible
            )
            visible_float = visible.float()
            if str(self.conf.refinement.footprint_error_reduction) == "max":
                masked_error = sampled_error.masked_fill(~visible, -1.0)
                child_error = masked_error.amax(dim=-1).clamp_min(0)
            else:
                error_weight = visible_float * local_alpha
                child_error = (sampled_error * error_weight).sum(
                    dim=-1
                ) / error_weight.sum(dim=-1).clamp_min(1e-08)
            child_alpha = local_alpha.masked_fill(~visible, 0).amax(dim=-1)
            normalized_depth_error = (
                depth[..., None] - sampled_depth
            ).abs() / depth_tolerance.clamp_min(1e-06)
            depth_agreement = (
                torch.exp(-normalized_depth_error).masked_fill(~visible, 0).amax(dim=-1)
            )
            child_visibility.append(visible.any(dim=-1))
            child_errors.append(child_error)
            child_alphas.append(child_alpha)
            child_depth_scores.append(depth_agreement)
        return (
            torch.cat(child_visibility, dim=2),
            torch.cat(child_errors, dim=2),
            torch.cat(child_alphas, dim=2),
            torch.cat(child_depth_scores, dim=2),
        )

    def _select_refinement_parents(
        self,
        state: ARRefineSpawnState,
        chunk_data: dict[str, Any],
        prefix_render: dict[str, Any],
    ) -> RefineSelection:
        """Retrieve top parents from real ellipse footprint evidence."""
        target_rgb = chunk_data["context"]["image"]
        (child_visible_flat, child_error_flat, child_alpha_flat, child_depth_flat) = (
            self._footprint_child_evidence(prefix_render, target_rgb)
        )
        (batch, views, children_total) = child_visible_flat.shape
        group = self._gaussians_per_parent
        if children_total % group:
            raise RuntimeError("Gaussian state lost exact parent/child grouping")
        parents = children_total // group
        child_visible = child_visible_flat.reshape(batch, views, parents, group)
        child_error = child_error_flat.reshape(batch, views, parents, group)
        child_alpha = child_alpha_flat.reshape(batch, views, parents, group)
        child_depth = child_depth_flat.reshape(batch, views, parents, group)
        weights = child_visible.float()
        denominator = weights.sum(dim=(1, 3)).clamp_min(1.0)
        parent_error = (child_error * weights).sum(dim=(1, 3)) / denominator
        parent_alpha = (child_alpha * weights).sum(dim=(1, 3)) / denominator
        parent_depth = (child_depth * weights).sum(dim=(1, 3)) / denominator
        coverage = weights.mean(dim=(1, 3))
        eligible = child_visible.any(dim=(1, 3))
        score = (
            parent_error * float(self.conf.refinement.mse_score_weight)
            + parent_alpha * float(self.conf.refinement.alpha_score_weight)
            + coverage * float(self.conf.refinement.coverage_score_weight)
            + parent_depth * float(self.conf.refinement.depth_score_weight)
        )
        rank_score = score.masked_fill(~eligible, torch.finfo(score.dtype).min)
        retrieve_count = min(int(self.conf.refinement.max_parents), parents)
        parent_indices = torch.topk(
            rank_score, retrieve_count, dim=1, largest=True, sorted=True
        ).indices
        valid_mask = torch.gather(eligible, 1, parent_indices)
        parent_scores = torch.gather(score, 1, parent_indices)
        parent_alphas = torch.gather(parent_alpha, 1, parent_indices)
        selected_visible = self._gather_parents(
            child_visible.permute(0, 2, 1, 3), parent_indices
        ).permute(0, 2, 1, 3)
        return RefineSelection(
            parent_indices=parent_indices,
            valid_mask=valid_mask,
            parent_scores=parent_scores,
            parent_alphas=parent_alphas,
            child_visible=selected_visible,
        )


__all__ = ["SpatialMemoryRefinement"]
