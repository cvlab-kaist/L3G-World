# Copyright (c) 2026 L3G-World Authors.
# See NOTICE for the retained ZipSplat attribution and license.
"""Deterministic error/coverage-based patch selection for streaming GaussianMemoryBase."""

from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class AdaptiveSpawnSelection:
    """One batch-shared K-means pool and exact parent budget."""

    candidate_indices: Tensor
    eligible_counts: Tensor
    low_alpha_counts: Tensor
    high_mse_counts: Tensor
    intersection_counts: Tensor
    candidate_fraction: Tensor
    no_visible_gaussians: Tensor
    parent_count: int
    total_patch_tokens: int

    @property
    def candidate_count(self) -> int:
        return int(self.candidate_indices.shape[1])


@dataclass(frozen=True)
class AdaptiveSpawnEvidence:
    """Pixel evidence reduced onto the exact DA3 patch-token lattice."""

    alpha_patch: Tensor
    mse_pixel: Tensor
    mse_patch: Tensor
    low_alpha: Tensor
    high_mse: Tensor
    eligible: Tensor
    score: Tensor
    rank_score: Tensor
    no_visible_gaussians: Tensor


def _reduce_counts(counts: Tensor, reduction: str) -> int:
    if reduction == "max":
        return int(counts.max().item())
    if reduction == "mean":
        return int(torch.round(counts.float().mean()).item())
    if reduction == "min":
        return int(counts.min().item())
    raise ValueError("adaptive_spawn.batch_reduction must be max, mean, or min")


def _balanced_union_candidates(
    evidence: AdaptiveSpawnEvidence,
    *,
    candidate_count: int,
    low_alpha_threshold: float,
    high_mse_threshold: float,
) -> Tensor:
    """Select the alpha/MSE union without letting one score erase the other.

    Half of a truncated pool is first reserved for the strongest low-alpha
    patches and half for the strongest high-MSE patches. Intersections are
    de-duplicated, then remaining union members and finally fallback patches
    fill unused slots. Stable sorting makes equal-score behavior deterministic.
    """
    flat_low = evidence.low_alpha.flatten(1)
    flat_mse = evidence.high_mse.flatten(1)
    flat_union = evidence.eligible.flatten(1)
    alpha_severity = (
        ((low_alpha_threshold - evidence.alpha_patch) / max(low_alpha_threshold, 1e-08))
        .clamp(0, 1)
        .flatten(1)
    )
    mse_severity = (
        (evidence.mse_patch / max(high_mse_threshold, 1e-08) - 1.0)
        .clamp(0, 1)
        .flatten(1)
    )
    union_severity = torch.maximum(alpha_severity, mse_severity)
    selected_per_batch: list[Tensor] = []
    alpha_quota = (candidate_count + 1) // 2
    mse_quota = candidate_count // 2
    for batch_index in range(flat_union.shape[0]):
        chosen = torch.zeros_like(flat_union[batch_index])
        selected: list[Tensor] = []

        def take(mask: Tensor, score: Tensor, limit: int) -> None:
            if limit <= 0:
                return
            available = torch.where(mask & ~chosen)[0]
            if not int(available.numel()):
                return
            order = torch.argsort(score[available], descending=True, stable=True)
            take_indices = available[order[:limit]]
            chosen[take_indices] = True
            selected.append(take_indices)

        take(flat_low[batch_index], alpha_severity[batch_index], alpha_quota)
        take(flat_mse[batch_index], mse_severity[batch_index], mse_quota)
        used = sum((int(indices.numel()) for indices in selected))
        take(
            flat_union[batch_index], union_severity[batch_index], candidate_count - used
        )
        used = sum((int(indices.numel()) for indices in selected))
        take(
            torch.ones_like(chosen), union_severity[batch_index], candidate_count - used
        )
        result = torch.cat(selected)
        if int(result.numel()) != candidate_count:
            raise RuntimeError("balanced union selector failed to fill its pool")
        selected_per_batch.append(result)
    return torch.stack(selected_per_batch)


@torch.no_grad()
def compute_adaptive_spawn_evidence(
    rendered_rgb: Tensor,
    alphas: Tensor,
    target_rgb: Tensor,
    *,
    patch_size: int,
    has_previous_gaussians: bool,
    low_alpha_threshold: float,
    high_mse_threshold: float,
    visible_alpha_threshold: float,
) -> AdaptiveSpawnEvidence:
    """Reduce render error/coverage to the lattice used by DA3 tokens.

    The configured image dimensions are exact multiples of ``patch_size``.
    Consequently adaptive average pooling is an exact average over every
    non-overlapping image patch, in the same view-major raster order as the
    flattened DA3 patch tokens used by K-means.
    """
    if rendered_rgb.shape != target_rgb.shape or rendered_rgb.ndim != 5:
        raise ValueError("rendered_rgb and target_rgb must match [B,V,3,H,W]")
    if alphas.shape != rendered_rgb.shape[:2] + (1,) + rendered_rgb.shape[-2:]:
        raise ValueError("alphas must be [B,V,1,H,W]")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if not 0 < low_alpha_threshold <= 1:
        raise ValueError("adaptive low_alpha_threshold must be in (0,1]")
    if high_mse_threshold <= 0 or visible_alpha_threshold < 0:
        raise ValueError("adaptive MSE/visibility thresholds are invalid")
    (height, width) = rendered_rgb.shape[-2:]
    if height % patch_size or width % patch_size:
        raise ValueError("RGB dimensions must be divisible by patch_size")
    (patch_h, patch_w) = (height // patch_size, width // patch_size)
    alpha_patch = F.adaptive_avg_pool2d(
        alphas.flatten(0, 1).float(), (patch_h, patch_w)
    ).reshape(rendered_rgb.shape[0], rendered_rgb.shape[1], patch_h, patch_w)
    mse_pixel = (
        (rendered_rgb.float().clamp(0, 1) - target_rgb.float())
        .square()
        .mean(dim=2, keepdim=True)
    )
    mse_patch = F.adaptive_avg_pool2d(
        mse_pixel.flatten(0, 1), (patch_h, patch_w)
    ).reshape(rendered_rgb.shape[0], rendered_rgb.shape[1], patch_h, patch_w)
    no_visible = alpha_patch.amax(dim=(1, 2, 3)) <= visible_alpha_threshold
    if not has_previous_gaussians:
        no_visible = torch.ones_like(no_visible)
    low_alpha = alpha_patch < low_alpha_threshold
    high_mse = mse_patch > high_mse_threshold
    eligible = low_alpha | high_mse
    eligible = torch.where(
        no_visible[:, None, None, None], torch.ones_like(eligible), eligible
    )
    score = (
        (low_alpha_threshold - alpha_patch) / max(low_alpha_threshold, 1e-08)
    ).clamp_min(0)
    score = score + (mse_patch / high_mse_threshold).clamp(0, 4)
    rank_score = score + eligible.to(score.dtype) * 8.0
    return AdaptiveSpawnEvidence(
        alpha_patch=alpha_patch,
        mse_pixel=mse_pixel,
        mse_patch=mse_patch,
        low_alpha=low_alpha,
        high_mse=high_mse,
        eligible=eligible,
        score=score,
        rank_score=rank_score,
        no_visible_gaussians=no_visible,
    )


@torch.no_grad()
def select_adaptive_spawn_candidates(
    rendered_rgb: Tensor,
    alphas: Tensor,
    target_rgb: Tensor,
    *,
    patch_size: int,
    has_previous_gaussians: bool,
    low_alpha_threshold: float,
    high_mse_threshold: float,
    visible_alpha_threshold: float,
    min_candidate_ratio: float,
    max_candidate_ratio: float,
    min_gaussians: int,
    max_gaussians: int,
    gaussians_per_parent: int,
    batch_reduction: str = "max",
    parent_cap: int | None = None,
    selection_mode: str = "score_sum",
) -> AdaptiveSpawnSelection:
    """Select RGB-MSE/alpha candidates and interpolate a parent budget.

    A single query count is required by the dense batched Gaussian tensor and
    causal attention cache. Candidate evidence is therefore reduced across a
    batch (conservative ``max`` by default), while every sample retains its own
    top-scoring candidate indices. Spatial AR has batch size one and is exact.
    """
    if gaussians_per_parent <= 0:
        raise ValueError("gaussians_per_parent must be positive")
    if min_gaussians <= 0 or max_gaussians < min_gaussians:
        raise ValueError("adaptive Gaussian bounds require max >= min > 0")
    if min_gaussians % gaussians_per_parent or max_gaussians % gaussians_per_parent:
        raise ValueError(
            "adaptive Gaussian bounds must be divisible by Gaussians per parent"
        )
    evidence = compute_adaptive_spawn_evidence(
        rendered_rgb,
        alphas,
        target_rgb,
        patch_size=patch_size,
        has_previous_gaussians=has_previous_gaussians,
        low_alpha_threshold=low_alpha_threshold,
        high_mse_threshold=high_mse_threshold,
        visible_alpha_threshold=visible_alpha_threshold,
    )
    (height, width) = rendered_rgb.shape[-2:]
    (patch_h, patch_w) = (height // patch_size, width // patch_size)
    total = int(rendered_rgb.shape[1] * patch_h * patch_w)
    if not 0 < min_candidate_ratio < max_candidate_ratio <= 1:
        raise ValueError("adaptive candidate ratios require 0 < min < max <= 1")
    min_candidate_tokens = max(1, round(total * min_candidate_ratio))
    max_candidate_tokens = min(total, round(total * max_candidate_ratio))
    if min_candidate_tokens >= max_candidate_tokens:
        raise ValueError(
            "adaptive candidate ratios produce fewer than two distinct thresholds"
        )
    if selection_mode not in {"score_sum", "union_balanced"}:
        raise ValueError(
            "adaptive_spawn.selection_mode must be score_sum or union_balanced"
        )
    flat_score = evidence.rank_score.reshape(rendered_rgb.shape[0], total)
    eligible_counts = evidence.eligible.reshape(rendered_rgb.shape[0], total).sum(dim=1)
    low_alpha_counts = evidence.low_alpha.reshape(rendered_rgb.shape[0], total).sum(
        dim=1
    )
    high_mse_counts = evidence.high_mse.reshape(rendered_rgb.shape[0], total).sum(dim=1)
    intersection_counts = (
        (evidence.low_alpha & evidence.high_mse)
        .reshape(rendered_rgb.shape[0], total)
        .sum(dim=1)
    )
    reduced_count = _reduce_counts(eligible_counts, batch_reduction)
    min_parents = min_gaussians // gaussians_per_parent
    max_parents = max_gaussians // gaussians_per_parent
    progress = (reduced_count - min_candidate_tokens) / (
        max_candidate_tokens - min_candidate_tokens
    )
    progress = min(max(progress, 0.0), 1.0)
    parent_count = int(round(min_parents + progress * (max_parents - min_parents)))
    if bool(evidence.no_visible_gaussians.any()):
        parent_count = max_parents
    if parent_cap is not None:
        if parent_cap <= 0:
            raise ValueError("parent_cap must be positive")
        parent_count = min(parent_count, int(parent_cap))
    parent_count = min(parent_count, total)
    candidate_count = min(total, max(parent_count, reduced_count))
    if selection_mode == "union_balanced":
        candidate_indices = _balanced_union_candidates(
            evidence,
            candidate_count=candidate_count,
            low_alpha_threshold=low_alpha_threshold,
            high_mse_threshold=high_mse_threshold,
        )
    else:
        candidate_indices = torch.topk(
            flat_score, candidate_count, dim=1, largest=True, sorted=True
        ).indices
    return AdaptiveSpawnSelection(
        candidate_indices=candidate_indices,
        eligible_counts=eligible_counts,
        low_alpha_counts=low_alpha_counts,
        high_mse_counts=high_mse_counts,
        intersection_counts=intersection_counts,
        candidate_fraction=eligible_counts.float() / total,
        no_visible_gaussians=evidence.no_visible_gaussians,
        parent_count=parent_count,
        total_patch_tokens=total,
    )
