# Copyright (c) 2026 L3G-World Authors.
# See NOTICE for the retained ZipSplat attribution and license.
"""Joint spawning and refinement with interleaved global attention."""

from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
import torch
from torch import Tensor, nn
from l3g_world.src.l3g_mem.components.update.adaptive_spawn import (
    AdaptiveSpawnSelection,
    select_adaptive_spawn_candidates,
)
from splatfactory.models.modules.transformer_block import (
    CrossAttentionBlock,
    SelfAttentionBlock,
)
from l3g_world.src.l3g_mem.components.update.causal_memory import CausalMemory
from l3g_world.src.l3g_mem.components.update.refinement import (
    ARRefineSpawnState,
    RefineSelection,
    MemoryRefinement,
)


@dataclass
class RefinementContext:
    """Selected old parents and mutable refinement tokens."""

    state: ARRefineSpawnState
    selection: RefineSelection
    old_gaussians: Tensor
    old_tokens: Tensor
    old_colors: Tensor
    refine_tokens: Tensor
    refine_global_updates: list[Tensor]
    spawn_global_updates: list[Tensor]


class JointTokenProcessing(MemoryRefinement):
    """Full three-stage refiner and spawner with per-stage global exchange."""

    default_conf = {
        "global_attention": {
            "num_blocks": 3,
            "num_heads": 24,
            "mlp_ratio": 4.0,
            "layer_scale": 0.01,
            "initial_residual_gate": 0.0,
        }
    }
    required_data_keys = ["chunks"]

    def _init(self, conf) -> None:
        CausalMemory._init(self, conf)
        refine = conf.refinement
        global_attention = conf.global_attention
        if not bool(refine.enabled):
            raise ValueError("L3G-Mem requires refinement.enabled=true")
        if int(refine.max_parents) <= 0:
            raise ValueError("refinement.max_parents must be positive")
        if float(refine.min_projected_mse) < 0:
            raise ValueError("refinement.min_projected_mse cannot be negative")
        if float(refine.visible_alpha_threshold) < 0:
            raise ValueError("refinement.visible_alpha_threshold cannot be negative")
        if float(refine.mse_score_weight) < 0 or float(refine.alpha_score_weight) < 0:
            raise ValueError("refinement MSE/alpha score weights cannot be negative")
        if int(refine.embed_dim) != self.embed_dim:
            raise ValueError(
                f"the joint refiner must use the spawner width: refinement.embed_dim={int(refine.embed_dim)} != {self.embed_dim}"
            )
        if int(refine.num_blocks) != self.num_layers:
            raise ValueError(
                f"the joint refiner needs one cross/self block per GaussianMemoryBase feature stage ({self.num_layers})"
            )
        if int(global_attention.num_blocks) != self.num_layers:
            raise ValueError(
                f"Global attention must run after every token-processing stage: expected {self.num_layers} blocks"
            )
        refine_heads = int(refine.num_heads)
        global_heads = int(global_attention.num_heads)
        if refine_heads <= 0 or self.embed_dim % refine_heads:
            raise ValueError("model width must be divisible by refinement.num_heads")
        if global_heads <= 0 or self.embed_dim % global_heads:
            raise ValueError(
                "model width must be divisible by global_attention.num_heads"
            )
        self._gaussians_per_parent = int(conf.gaussians_per_prototype)
        self._gaussian_param_dim = 11 + 3 * (int(conf.gaussian_head.sh_degree) + 1) ** 2
        self._refine_dim = self.embed_dim
        self.refine_parent_projection = nn.Linear(self.embed_dim, self.embed_dim)
        nn.init.eye_(self.refine_parent_projection.weight)
        nn.init.zeros_(self.refine_parent_projection.bias)
        self.refine_color_projection = nn.Linear(
            int(conf.color_skip_dim), self.embed_dim
        )
        self.refine_age_projection = nn.Sequential(
            nn.Linear(1, self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        self.refine_query_norm = nn.LayerNorm(self.embed_dim)
        self.refine_cross_attention = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dim=self.embed_dim,
                    num_heads=refine_heads,
                    mlp_ratio=float(refine.mlp_ratio),
                    qk_norm=True,
                    init_values=float(refine.layer_scale),
                )
                for _ in range(self.num_layers)
            ]
        )
        self.refine_self_attention = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=self.embed_dim,
                    num_heads=refine_heads,
                    mlp_ratio=float(refine.mlp_ratio),
                    qk_norm=True,
                    init_values=float(refine.layer_scale),
                )
                for _ in range(self.num_layers)
            ]
        )
        self.joint_token_type_embeddings = nn.Parameter(torch.zeros(2, self.embed_dim))
        nn.init.normal_(self.joint_token_type_embeddings, std=0.02)
        self.global_attention_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=self.embed_dim,
                    num_heads=global_heads,
                    mlp_ratio=float(global_attention.mlp_ratio),
                    qk_norm=True,
                    init_values=float(global_attention.layer_scale),
                )
                for _ in range(self.num_layers)
            ]
        )
        self.global_attention_residual_gates = nn.Parameter(
            torch.full(
                (self.num_layers, 2), float(global_attention.initial_residual_gate)
            )
        )
        self.joint_refine_token_delta = nn.Linear(self.embed_dim, self.embed_dim)
        self.joint_refine_gaussian_delta = nn.Linear(
            self.embed_dim, self._gaussians_per_parent * (self._gaussian_param_dim + 1)
        )
        nn.init.zeros_(self.joint_refine_token_delta.weight)
        nn.init.zeros_(self.joint_refine_token_delta.bias)
        nn.init.zeros_(self.joint_refine_gaussian_delta.weight)
        nn.init.zeros_(self.joint_refine_gaussian_delta.bias)
        with torch.no_grad():
            bias = self.joint_refine_gaussian_delta.bias.view(
                self._gaussians_per_parent, self._gaussian_param_dim + 1
            )
            bias[:, -1].fill_(float(refine.initial_gate_bias))
        self._refine_gaussian_updates_enabled = True

    def set_refine_gaussian_updates_enabled(self, enabled: bool) -> None:
        """Apply or suppress decoded Gaussian residuals during evaluation.

        Suppression does not skip refinement computation: selected queries run
        through all three refiner stages, mutable parent tokens are updated,
        and spawn tokens receive the normal global-attention exchange.  Only
        the scatter of proposed Gaussian parameters into the persistent map is
        replaced by an identity update.
        """
        self._refine_gaussian_updates_enabled = bool(enabled)

    def _refine_attention_blocks(self) -> tuple[nn.Module, ...]:
        return tuple(self.refine_cross_attention)

    def _refine_cache_layer_indices(self) -> tuple[int, ...]:
        return tuple(range(self.num_layers))

    def _project_refine_patch_context(self, patches: Tensor) -> Tensor:
        return patches

    def _spawn_selection_from_prefix(
        self,
        chunk_data: dict[str, Any],
        state: ARRefineSpawnState,
        prefix_render: dict[str, Any],
    ) -> AdaptiveSpawnSelection | None:
        """Route spawning and refinement from the same pre-refinement prefix render."""
        if not bool(self.conf.adaptive_spawn.enabled):
            return None
        context = chunk_data["context"]
        adaptive = self.conf.adaptive_spawn
        parent_cap = int(self.eval_query_count_override)
        return select_adaptive_spawn_candidates(
            prefix_render["rendering"].detach(),
            prefix_render["alphas"].detach(),
            context["image"],
            patch_size=int(self.patch_size),
            has_previous_gaussians=state.num_gaussians > 0,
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

    def _prepare_refine_runtime(
        self, state: ARRefineSpawnState, selection: RefineSelection, *, chunk_index: int
    ) -> RefinementContext:
        """Gather the sparse old map records and initialize refiner queries."""
        indices = selection.parent_indices
        (batch, _) = indices.shape
        group = self._gaussians_per_parent
        gaussian_groups = state.raw_gaussians.data_.reshape(
            batch, state.num_parents, group, self._gaussian_param_dim
        )
        old_gaussians = self._gather_parents(gaussian_groups, indices)
        old_tokens = self._gather_parents(state.parent_tokens, indices)
        old_colors = self._gather_parents(state.color_tokens, indices)
        parent_chunk = self._gather_parents(state.parent_chunk, indices)
        age = (int(chunk_index) - parent_chunk).float().clamp_min(0)
        age = age / max(1, int(self.conf.temporal_window_chunks))
        refine_tokens = self.refine_parent_projection(old_tokens)
        refine_tokens = refine_tokens + self.refine_color_projection(old_colors)
        refine_tokens = refine_tokens + self.refine_age_projection(age[..., None])
        refine_tokens = self.refine_query_norm(refine_tokens)
        return RefinementContext(
            state=state,
            selection=selection,
            old_gaussians=old_gaussians,
            old_tokens=old_tokens,
            old_colors=old_colors,
            refine_tokens=refine_tokens,
            refine_global_updates=[],
            spawn_global_updates=[],
        )

    def _run_self(self, block: nn.Module, tokens: Tensor, mask: Tensor) -> Tensor:
        return block(tokens, attn_mask=mask)

    @staticmethod
    def _masked_token_norm(values: Tensor, valid: Tensor) -> Tensor:
        norms = values.norm(dim=-1) * valid.float()
        return norms.sum(dim=1) / valid.sum(dim=1).clamp_min(1)

    def _process_joint_attention_layer(
        self,
        runtime: RefinementContext,
        spawn_tokens: Tensor,
        *,
        layer_index: int,
        sdpa_backend: str = "auto",
    ) -> Tensor:
        """Run refine CA/SA, then global SA after this spawn SA stage."""
        selection = runtime.selection
        (batch, retrieved) = selection.parent_indices.shape
        refine_before = runtime.refine_tokens
        refine_tokens = self._refine_cross_with_patch_cache(
            self.refine_cross_attention[layer_index],
            layer_index,
            refine_before,
            runtime.state.refine_patch_cache,
            sdpa_backend=sdpa_backend,
        )
        refine_tokens = torch.where(
            selection.valid_mask[..., None], refine_tokens, refine_before
        )
        safe_valid = selection.valid_mask.clone()
        no_valid = ~safe_valid.any(dim=1)
        if bool(no_valid.any()):
            safe_valid[no_valid, 0] = True
        refine_self_mask = safe_valid[:, None, :].expand(-1, retrieved, -1)
        refined = self._run_self(
            self.refine_self_attention[layer_index], refine_tokens, refine_self_mask
        )
        refine_tokens = torch.where(
            selection.valid_mask[..., None], refined, refine_tokens
        )
        global_input = torch.cat(
            [
                refine_tokens + self.joint_token_type_embeddings[0],
                spawn_tokens + self.joint_token_type_embeddings[1],
            ],
            dim=1,
        )
        global_valid = torch.cat(
            [
                selection.valid_mask,
                torch.ones(
                    batch,
                    spawn_tokens.shape[1],
                    dtype=torch.bool,
                    device=spawn_tokens.device,
                ),
            ],
            dim=1,
        )
        global_mask = global_valid[:, None, :].expand(-1, global_input.shape[1], -1)
        global_output = self._run_self(
            self.global_attention_blocks[layer_index], global_input, global_mask
        )
        global_delta = global_output - global_input
        refine_delta = global_delta[:, :retrieved]
        spawn_delta = global_delta[:, retrieved:]
        gates = self.global_attention_residual_gates[layer_index].tanh()
        has_refinement = selection.valid_mask.any(dim=1)[:, None, None]
        effective_refine = refine_delta * gates[0] * selection.valid_mask[..., None]
        effective_spawn = spawn_delta * gates[1] * has_refinement
        runtime.refine_tokens = refine_tokens + effective_refine
        runtime.refine_global_updates.append(
            self._masked_token_norm(effective_refine, selection.valid_mask)
        )
        runtime.spawn_global_updates.append(effective_spawn.norm(dim=-1).mean(dim=1))
        return spawn_tokens + effective_spawn

    def _zero_refine_stats(self, reference: Tensor) -> dict[str, Tensor]:
        batch = int(reference.shape[0])
        zero_float = reference.new_zeros(batch)
        zero_long = torch.zeros(batch, dtype=torch.long, device=reference.device)
        return {
            "num_refined_parents": zero_long,
            "num_refined_children": zero_long,
            "refine_parent_score": zero_float,
            "refine_parent_alpha": zero_float,
            "refine_gate_mean": zero_float,
            "refine_residual_regularizer": zero_float,
            "refine_token_regularizer": zero_float,
            "global_attention_gate_magnitude": zero_float,
            "token_gaussian_auxiliary": zero_float,
            "refine_global_update": zero_float,
            "spawn_global_update": zero_float,
            "global_attention_refine_gate": zero_float,
            "global_attention_spawn_gate": zero_float,
            "refine_gaussian_updates_enabled": reference.new_full(
                (batch,), float(getattr(self, "_refine_gaussian_updates_enabled", True))
            ),
        }


__main_model__ = JointTokenProcessing
