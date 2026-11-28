# Copyright (c) 2026 L3G-World Authors.
# See NOTICE for the retained ZipSplat attribution and license.
"""L3G-Mem: autoregressive Gaussian spawning, refinement, and latent feature lifting."""

from __future__ import annotations
from dataclasses import replace
from typing import Any
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from splatfactory.gaussians import Gaussians
from splatfactory.models.modules import transformer_block
from l3g_world.src.l3g_mem.components.update.refinement import ARRefineSpawnState
from l3g_world.src.l3g_mem.components.attention.joint_processing import (
    RefinementContext,
)
from l3g_world.src.l3g_mem.components.update.retrieval import (
    SpatialMemoryRefinement,
)
from l3g_world.src.l3g_mem.components.latent.lifting import LatentMemory


class L3GMem(LatentMemory):
    """Joint Gaussian and VAE-latent memory decoder."""

    default_conf = {}

    def _init(self, conf) -> None:
        super()._init(conf)
        color_dim = int(conf.color_skip_dim)
        self._joint_decoder_input_dim = self.embed_dim + color_dim + self._vae_token_dim
        self._vae_output_width = self._gaussians_per_parent * self._vae_feature_dim
        self._geometry_refine_width = self._gaussians_per_parent * (
            self._gaussian_param_dim + 1
        )
        self._vae_refine_width = self._gaussians_per_parent * (
            self._vae_feature_dim + 1
        )
        self.gaussian_head.gaussian_head = self._expand_decoder(
            self.gaussian_head.gaussian_head,
            input_dim=self._joint_decoder_input_dim,
            extra_output_dim=self._vae_output_width,
        )
        self.joint_refine_gaussian_delta = self._expand_linear(
            self.joint_refine_gaussian_delta,
            input_dim=self._joint_decoder_input_dim,
            extra_output_dim=self._vae_refine_width,
            zero_new_outputs=True,
        )
        with torch.no_grad():
            vae_bias = self.joint_refine_gaussian_delta.bias[
                self._geometry_refine_width :
            ].view(self._gaussians_per_parent, self._vae_feature_dim + 1)
            vae_bias[:, -1].fill_(float(conf.vae_memory.initial_gate_bias))
        self.refine_color_projection = self._expand_linear(
            self.refine_color_projection,
            input_dim=color_dim + self._vae_token_dim,
            extra_output_dim=0,
            zero_new_outputs=False,
        )
        self.joint_refine_token_delta = self._expand_linear(
            self.joint_refine_token_delta,
            input_dim=self._joint_decoder_input_dim,
            extra_output_dim=0,
            zero_new_outputs=False,
        )
        self.vae_refine_token_delta = nn.Linear(
            self._joint_decoder_input_dim, self._vae_token_dim
        )
        nn.init.zeros_(self.vae_refine_token_delta.weight)
        nn.init.zeros_(self.vae_refine_token_delta.bias)
        self.vae_feature_head.feature_decoder = nn.Identity()
        for obsolete in (
            "vae_scene_projection",
            "vae_color_projection",
            "vae_gaussian_projection",
            "vae_memory_norm",
            "vae_refine_feature_delta",
            "vae_token_feature_decoder",
        ):
            delattr(self, obsolete)

    @staticmethod
    def _expand_decoder(
        old: nn.Sequential, *, input_dim: int, extra_output_dim: int
    ) -> nn.Sequential:
        """Widen an MLP decoder without changing its original function."""
        if len(old) != 2 or not isinstance(old[0], transformer_block.Mlp):
            raise TypeError("expected the released Mlp + Linear decoder")
        (old_mlp, old_output) = old
        expanded_mlp = transformer_block.Mlp(
            in_features=input_dim,
            hidden_features=old_mlp.fc1.out_features,
            out_features=old_mlp.fc2.out_features,
        )
        expanded_output = nn.Linear(
            old_output.in_features, old_output.out_features + int(extra_output_dim)
        )
        with torch.no_grad():
            expanded_mlp.fc1.weight.zero_()
            expanded_mlp.fc1.weight[:, : old_mlp.fc1.in_features].copy_(
                old_mlp.fc1.weight
            )
            expanded_mlp.fc1.bias.copy_(old_mlp.fc1.bias)
            expanded_mlp.fc2.load_state_dict(old_mlp.fc2.state_dict())
            expanded_output.weight[: old_output.out_features].copy_(old_output.weight)
            expanded_output.bias[: old_output.out_features].copy_(old_output.bias)
        return nn.Sequential(expanded_mlp, expanded_output)

    @staticmethod
    def _expand_linear(
        old: nn.Linear, *, input_dim: int, extra_output_dim: int, zero_new_outputs: bool
    ) -> nn.Linear:
        expanded = nn.Linear(
            input_dim,
            old.out_features + int(extra_output_dim),
            bias=old.bias is not None,
        )
        with torch.no_grad():
            expanded.weight.zero_()
            if expanded.bias is not None:
                expanded.bias.zero_()
            expanded.weight[: old.out_features, : old.in_features].copy_(old.weight)
            if old.bias is not None:
                expanded.bias[: old.out_features].copy_(old.bias)
            if extra_output_dim and (not zero_new_outputs):
                nn.init.kaiming_uniform_(expanded.weight[old.out_features :], a=5**0.5)
        return expanded

    def _prepare_refine_runtime(
        self, state: ARRefineSpawnState, selection, *, chunk_index: int
    ) -> RefinementContext:
        """Initialize the refiner from scene + persistent color/Wan + age."""
        vae_enabled = getattr(self, "vae_lifting_enabled", True)
        if vae_enabled and state.vae_parent_tokens is None:
            raise RuntimeError("refiner state has no persistent Wan tokens")
        indices = selection.parent_indices
        batch = int(indices.shape[0])
        group = self._gaussians_per_parent
        gaussian_groups = state.raw_gaussians.data_.reshape(
            batch, state.num_parents, group, self._gaussian_param_dim
        )
        old_gaussians = self._gather_parents(gaussian_groups, indices)
        old_tokens = self._gather_parents(state.parent_tokens, indices)
        old_colors = self._gather_parents(state.color_tokens, indices)
        old_vae = (
            self._gather_parents(state.vae_parent_tokens, indices)
            if vae_enabled
            else old_colors.new_zeros(*old_colors.shape[:2], self._vae_token_dim)
        )
        parent_chunk = self._gather_parents(state.parent_chunk, indices)
        age = (int(chunk_index) - parent_chunk).float().clamp_min(0)
        age = age / max(1, int(self.conf.temporal_window_chunks))
        refine_tokens = self.refine_parent_projection(old_tokens)
        refine_tokens = refine_tokens + self.refine_color_projection(
            torch.cat([old_colors, old_vae], dim=-1)
        )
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

    def _activate_gaussian_output(self, params: Tensor) -> Gaussians:
        group = self._gaussians_per_parent
        raw = rearrange(
            params, "B N (G C) -> B (N G) C", G=group, C=self._gaussian_param_dim
        )
        means_raw = raw[..., 0:3].clamp(-5.0, 5.0)
        means = torch.sign(means_raw) * torch.expm1(means_raw.abs())
        scales = F.softplus(raw[..., 3:6] - 4.0).clamp(1e-06, 15.0)
        quaternions = F.normalize(raw[..., 6:10], dim=-1)
        opacities = raw[..., 10].sigmoid()
        sh = rearrange(
            raw[..., 11:],
            "B N (K C) -> B N K C",
            K=int(self.gaussian_head.num_sh_coeffs),
            C=3,
        )
        return Gaussians.from_parameters(
            means=means,
            scales=scales,
            quats=quaternions,
            opacities=opacities,
            sh_coeffs=sh,
        )

    def _split_joint_decoder_output(self, output: Tensor) -> tuple[Gaussians, Tensor]:
        gaussian_width = int(self.gaussian_head.num_params)
        gaussian = self._activate_gaussian_output(output[..., :gaussian_width])
        features = rearrange(
            output[..., gaussian_width:],
            "B P (G C) -> B (P G) C",
            G=self._gaussians_per_parent,
            C=self._vae_feature_dim,
        )
        return (gaussian, features)

    def _decode_chunk(
        self, encoded: dict[str, Any], causal_scene_tokens: Tensor
    ) -> tuple[Gaussians, Tensor]:
        color = encoded["color_features"]
        vae = encoded["spawn_vae_attended_tokens"]
        if color is None:
            raise RuntimeError("joint decoder requires the persistent color token")
        joint_input = torch.cat([causal_scene_tokens, color, vae], dim=-1)
        with torch.autocast(device_type=joint_input.device.type, enabled=False):
            decoder = self.gaussian_head.gaussian_head
            if not getattr(self, "vae_lifting_enabled", True):
                width = int(self.gaussian_head.num_params)
                hidden = decoder[0](joint_input.float())
                geometry = F.linear(
                    hidden, decoder[1].weight[:width], decoder[1].bias[:width]
                )
                return (self._activate_gaussian_output(geometry), color)
            joint_output = decoder(joint_input.float())
        (gaussian, features) = self._split_joint_decoder_output(joint_output)
        encoded["spawn_vae_parent_tokens"] = vae
        encoded["spawn_vae_features"] = features
        return (gaussian, color)

    def _apply_refiner_output(
        self, runtime: RefinementContext
    ) -> tuple[ARRefineSpawnState, dict[str, Tensor]]:
        state = runtime.state
        vae_enabled = getattr(self, "vae_lifting_enabled", True)
        if vae_enabled and (
            state.vae_parent_tokens is None or state.vae_features is None
        ):
            raise RuntimeError("refinement state is missing Wan feature memory")
        selection = runtime.selection
        indices = selection.parent_indices
        (batch, retrieved) = indices.shape
        group = self._gaussians_per_parent
        if vae_enabled:
            old_vae_tokens = self._gather_parents(state.vae_parent_tokens, indices)
            old_feature_groups = self._gather_parents(
                state.vae_features.reshape(
                    batch, state.num_parents, group, self._vae_feature_dim
                ),
                indices,
            )
        vae_evidence = getattr(runtime, "vae_attended_tokens", None)
        if vae_evidence is None:
            raise RuntimeError("refiner VAE cross-attention was not executed")
        joint_input = torch.cat(
            [runtime.refine_tokens, runtime.old_colors, vae_evidence], dim=-1
        )
        if vae_enabled:
            joint_update = self.joint_refine_gaussian_delta(joint_input)
        else:
            head = self.joint_refine_gaussian_delta
            joint_update = F.linear(
                joint_input,
                head.weight[: self._geometry_refine_width],
                head.bias[: self._geometry_refine_width],
            )
        gaussian_update = joint_update[..., : self._geometry_refine_width].reshape(
            batch, retrieved, group, self._gaussian_param_dim + 1
        )
        raw_delta = gaussian_update[..., :-1]
        gate = gaussian_update[..., -1:].sigmoid()
        gate = gate * selection.valid_mask[..., None, None]
        visible_children = selection.child_visible.any(dim=1)
        if not bool(self.conf.refinement.update_invisible_children):
            gate = gate * visible_children[..., None]
        proposed_gaussians = self._apply_gaussian_residual(
            runtime.old_gaussians, raw_delta, gate
        )
        gaussian_updates_enabled = bool(
            getattr(self, "_refine_gaussian_updates_enabled", True)
        )
        updated_gaussians = (
            proposed_gaussians if gaussian_updates_enabled else runtime.old_gaussians
        )
        if vae_enabled:
            vae_update = joint_update[..., self._geometry_refine_width :].reshape(
                batch, retrieved, group, self._vae_feature_dim + 1
            )
            feature_delta = vae_update[..., :-1]
            vae_gate = vae_update[..., -1:].sigmoid()
            vae_gate = vae_gate * selection.valid_mask[..., None, None]
            if not bool(self.conf.refinement.update_invisible_children):
                vae_gate = vae_gate * visible_children[..., None]
            proposed_features = (
                old_feature_groups
                + vae_gate
                * float(self.conf.vae_memory.feature_delta_scale)
                * feature_delta
            )
        token_delta = self.joint_refine_token_delta(joint_input).tanh()
        token_delta = (
            token_delta
            * float(self.conf.refinement.token_update_scale)
            * selection.valid_mask[..., None]
        )
        updated_tokens = runtime.old_tokens + token_delta
        if vae_enabled:
            vae_token_delta = self.vae_refine_token_delta(joint_input).tanh()
            vae_token_delta = (
                vae_token_delta
                * float(self.conf.vae_memory.token_update_scale)
                * selection.valid_mask[..., None]
            )
            updated_vae_tokens = old_vae_tokens + vae_token_delta
        token_gaussian_auxiliary = raw_delta.new_zeros(batch)
        token_feature_auxiliary = raw_delta.new_zeros(batch)
        gaussian_groups = state.raw_gaussians.data_.reshape(
            batch, state.num_parents, group, self._gaussian_param_dim
        )
        updated_groups = self._scatter_parents(
            gaussian_groups, indices, updated_gaussians
        )
        updated_feature_groups = None
        if vae_enabled:
            updated_feature_groups = self._scatter_parents(
                state.vae_features.reshape(
                    batch, state.num_parents, group, self._vae_feature_dim
                ),
                indices,
                proposed_features,
            )
        all_parent_tokens = self._scatter_parents(
            state.parent_tokens, indices, updated_tokens
        )
        all_vae_tokens = (
            self._scatter_parents(state.vae_parent_tokens, indices, updated_vae_tokens)
            if vae_enabled
            else None
        )
        refined_state = ARRefineSpawnState(
            raw_gaussians=Gaussians(
                updated_groups.reshape(
                    batch, state.num_parents * group, self._gaussian_param_dim
                )
            ),
            parent_chunk=state.parent_chunk,
            parent_tokens=all_parent_tokens,
            color_tokens=state.color_tokens,
            refine_patch_cache=state.refine_patch_cache,
            temporal_cache=state.temporal_cache,
            vae_parent_tokens=all_vae_tokens,
            vae_features=updated_feature_groups.reshape(
                batch, state.num_parents * group, self._vae_feature_dim
            )
            if vae_enabled
            else None,
        )
        eligible_children = (selection.valid_mask[..., None] & visible_children)[
            ..., None
        ]
        residual_norm = (raw_delta.tanh().abs() * gate).mean(dim=(1, 2, 3))
        token_norm = token_delta.square().mean(dim=(1, 2))
        selected_score = (selection.parent_scores * selection.valid_mask.float()).sum(
            dim=1
        ) / selection.valid_mask.sum(dim=1).clamp_min(1)
        gate_mean = (gate * eligible_children).sum(
            dim=(1, 2, 3)
        ) / eligible_children.sum(dim=(1, 2, 3)).clamp_min(1)
        if vae_enabled:
            vae_gate_mean = (vae_gate * eligible_children).sum(
                dim=(1, 2, 3)
            ) / eligible_children.sum(dim=(1, 2, 3)).clamp_min(1)
        refine_shared = torch.stack(runtime.refine_global_updates).mean(dim=0)
        spawn_shared = torch.stack(runtime.spawn_global_updates).mean(dim=0)
        global_gates = self.global_attention_residual_gates.tanh().abs().mean(dim=0)
        stats = {
            "num_refined_parents": selection.valid_mask.sum(dim=1),
            "num_refined_children": eligible_children.sum(dim=(1, 2, 3)),
            "refine_parent_score": selected_score,
            "refine_parent_alpha": (
                selection.parent_alphas * selection.valid_mask.float()
            ).sum(dim=1)
            / selection.valid_mask.sum(dim=1).clamp_min(1),
            "refine_gate_mean": gate_mean.detach(),
            "refine_residual_regularizer": residual_norm,
            "refine_token_regularizer": token_norm,
            "global_attention_gate_magnitude": gate_mean,
            "token_gaussian_auxiliary": token_gaussian_auxiliary,
            "refine_global_update": refine_shared,
            "spawn_global_update": spawn_shared,
            "global_attention_refine_gate": global_gates[0].expand(batch),
            "global_attention_spawn_gate": global_gates[1].expand(batch),
            "refine_gaussian_updates_enabled": raw_delta.new_full(
                (batch,), float(gaussian_updates_enabled)
            ),
            "refine_vae_gate_mean": vae_gate_mean.detach()
            if vae_enabled
            else raw_delta.new_zeros(batch),
            "refine_vae_feature_residual_regularizer": (
                feature_delta.square() * vae_gate
            ).mean(dim=(1, 2, 3))
            if vae_enabled
            else raw_delta.new_zeros(batch),
            "refine_vae_token_regularizer": vae_token_delta.square().mean(dim=(1, 2))
            if vae_enabled
            else raw_delta.new_zeros(batch),
            "token_vae_feature_auxiliary": token_feature_auxiliary,
        }
        return (refined_state, stats)

    def _finish_refine_spawn_step(
        self,
        encoded: dict[str, Any],
        local_scene_tokens: Tensor,
        causal_scene_tokens: Tensor,
        state: ARRefineSpawnState | None,
        *,
        chunk_index: int,
        render_data: dict[str, Any],
        temporal_cache,
        refine_patch_cache,
        refine_stats: dict[str, Tensor],
        selection,
    ):
        (result, recurrent_state) = SpatialMemoryRefinement._finish_refine_spawn_step(
            self,
            encoded,
            local_scene_tokens,
            causal_scene_tokens,
            state,
            chunk_index=chunk_index,
            render_data=render_data,
            temporal_cache=temporal_cache,
            refine_patch_cache=refine_patch_cache,
            refine_stats=refine_stats,
            selection=selection,
        )
        if not getattr(self, "vae_lifting_enabled", True):
            return (result, recurrent_state)
        spawn_parent_tokens = encoded["spawn_vae_parent_tokens"]
        spawn_features = encoded["spawn_vae_features"]
        if state is None:
            all_parent_tokens = spawn_parent_tokens
            all_features = spawn_features
        else:
            if state.vae_parent_tokens is None or state.vae_features is None:
                raise RuntimeError("existing state is missing Wan feature memory")
            all_parent_tokens = torch.cat(
                [state.vae_parent_tokens, spawn_parent_tokens], dim=1
            )
            all_features = torch.cat([state.vae_features, spawn_features], dim=1)
        result |= {
            "new_gaussian_vae_features": spawn_features,
            "gaussian_vae_features": all_features,
            "vae_parent_tokens": all_parent_tokens,
        }
        result |= self._render_vae_state(
            result["raw_gaussians"], all_features, render_data
        )
        detach = bool(True)
        recurrent_state = replace(
            recurrent_state,
            vae_parent_tokens=all_parent_tokens.detach()
            if detach
            else all_parent_tokens,
            vae_features=all_features.detach() if detach else all_features,
        )
        result["ar_state"] = recurrent_state
        return (result, recurrent_state)

    def _forward(self, data):
        return self.forward_step(
            data, None, render_data=data, detach_cache=True, sdpa_backend="flash"
        )[0]


__main_model__ = L3GMem
