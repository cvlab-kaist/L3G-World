# Copyright (c) 2026 L3G-World Authors.
# See NOTICE for the retained ZipSplat attribution and license.
"""Latent feature lifting and recurrent memory attention."""

from __future__ import annotations
from copy import deepcopy
from dataclasses import replace
from typing import Any
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from splatfactory.gaussians import Gaussians
from l3g_world.src.l3g_mem.components.latent.rendering import (
    GaussianWanSHFeatureHead,
)
from splatfactory.models.modules import patch_embed, transformer_block
from l3g_world.src.l3g_mem.components.attention.causal_fusion import fuse_chunk_step
from l3g_world.src.l3g_mem.components.update.refinement import ARRefineSpawnState
from l3g_world.src.l3g_mem.components.update.retrieval import (
    SpatialMemoryRefinement,
)


class LatentMemory(SpatialMemoryRefinement):
    """VAE patch attention and Gaussian feature rendering."""

    default_conf = {
        "vae_memory": {
            "feature_dim": 16,
            "token_dim": 128,
            "num_heads": 2,
            "mlp_ratio": 4.0,
            "head_hidden_dim": 512,
            "feature_delta_scale": 1.0,
            "token_update_scale": 0.1,
            "initial_gate_bias": -2.0,
        }
    }

    def _init(self, conf) -> None:
        super()._init(conf)
        vae = conf.vae_memory
        feature_dim = int(vae.feature_dim)
        token_dim = int(vae.token_dim)
        heads = int(vae.num_heads)
        if feature_dim != 16:
            raise ValueError("Wan2.1 Gaussian memory requires 16-D features")
        if token_dim <= 0 or heads <= 0 or token_dim % heads:
            raise ValueError("vae_memory.token_dim must be divisible by num_heads")
        for name in ("feature_delta_scale", "token_update_scale"):
            if float(vae[name]) < 0:
                raise ValueError(f"vae_memory.{name} cannot be negative")
        if not bool(conf.with_color_skip) or self.color_embed is None:
            raise ValueError("Latent memory requires the RGB color-token branch")
        self._vae_feature_dim = feature_dim
        self._vae_token_dim = token_dim
        padded_height = int(conf.img_height)
        padded_width = int(conf.img_width)
        if padded_height % int(self.patch_size) or padded_width % int(self.patch_size):
            raise ValueError("Wan-memory RGB input must be patch-size divisible")
        self._vae_grid_height = padded_height // int(self.patch_size)
        self._vae_grid_width = padded_width // int(self.patch_size)
        self.vae_patch_embed = patch_embed.PatchEmbed(
            img_size=(self._vae_grid_height, self._vae_grid_width),
            patch_size=1,
            in_chans=feature_dim,
            embed_dim=token_dim,
            norm_layer=nn.LayerNorm,
        )
        self.vae_cross_attention = transformer_block.CrossAttentionBlock(
            dim=token_dim,
            num_heads=heads,
            mlp_ratio=float(vae.mlp_ratio),
            qk_norm=True,
            attn_mode="softmax",
            init_values=float(conf.fuse_layer_scale),
            separate_kv_proj=True,
        )
        color_dim = int(conf.color_skip_dim)
        gaussian_group_dim = self._gaussians_per_parent * self._gaussian_param_dim
        self.vae_scene_projection = nn.Linear(self.embed_dim, token_dim)
        self.vae_color_projection = nn.Linear(color_dim, token_dim)
        self.vae_gaussian_projection = nn.Sequential(
            nn.LayerNorm(gaussian_group_dim), nn.Linear(gaussian_group_dim, token_dim)
        )
        self.vae_memory_norm = nn.LayerNorm(token_dim)
        self.vae_feature_head = GaussianWanSHFeatureHead(
            {
                "embed_dim": token_dim,
                "hidden_dim": int(vae.head_hidden_dim),
                "gaussians_per_token": self._gaussians_per_parent,
                "vae_feature_dim": feature_dim,
                "feature_sh_degree": -1,
                "detach_geometry": True,
            }
        )
        residual_width = self._gaussians_per_parent * (feature_dim + 1)
        self.vae_refine_feature_delta = nn.Sequential(
            transformer_block.Mlp(
                in_features=token_dim,
                hidden_features=int(vae.head_hidden_dim),
                out_features=token_dim,
            ),
            nn.Linear(token_dim, residual_width),
        )
        nn.init.zeros_(self.vae_refine_feature_delta[-1].weight)
        nn.init.zeros_(self.vae_refine_feature_delta[-1].bias)
        with torch.no_grad():
            gate_bias = self.vae_refine_feature_delta[-1].bias.view(
                self._gaussians_per_parent, feature_dim + 1
            )
            gate_bias[:, -1].fill_(float(vae.initial_gate_bias))
        self.vae_refine_token_delta = nn.Linear(token_dim, token_dim)
        nn.init.zeros_(self.vae_refine_token_delta.weight)
        nn.init.zeros_(self.vae_refine_token_delta.bias)
        self.vae_token_feature_decoder = deepcopy(self.vae_feature_head.feature_decoder)

    def _encode_vae_patches(self, chunk_data: dict[str, Any]) -> Tensor:
        context = chunk_data["context"]
        if "vae_feature" not in context:
            raise KeyError("context is missing temporally compressed vae_feature")
        features = context["vae_feature"].float()
        if features.ndim != 5 or int(features.shape[2]) != self._vae_feature_dim:
            raise ValueError("context vae_feature must be [B,V,16,H,W]")
        (batch, views) = features.shape[:2]
        aligned = F.interpolate(
            rearrange(features, "B V C H W -> (B V) C H W"),
            size=(self._vae_grid_height, self._vae_grid_width),
            mode="bilinear",
            align_corners=False,
        )
        tokens = self.vae_patch_embed(aligned)
        return rearrange(tokens, "(B V) T D -> B (V T) D", B=batch, V=views)

    def _zero_refine_stats(self, reference: Tensor) -> dict[str, Tensor]:
        stats = super()._zero_refine_stats(reference)
        zero = reference.new_zeros(reference.shape[0])
        stats |= {
            "refine_vae_gate_mean": zero,
            "refine_vae_feature_residual_regularizer": zero,
            "refine_vae_token_regularizer": zero,
            "token_vae_feature_auxiliary": zero,
        }
        return stats

    def _render_vae_state(
        self, gaussians: Gaussians, features: Tensor, render_data: dict[str, Any]
    ) -> dict[str, Tensor]:
        target = render_data["target"]
        if "vae_feature" not in target:
            raise KeyError("target is missing duplicated-T=5 vae_feature")
        coefficients = features.float()[:, :, None, :]
        with torch.autocast(device_type=features.device.type, enabled=False):
            (rendered, alpha) = self.vae_feature_head._render_vae_features(
                gaussians,
                coefficients,
                target["camera"],
                target["pose"],
                target["image"],
                target["vae_feature"],
            )
        if tuple(rendered.shape[-2:]) != (60, 104):
            raise RuntimeError(
                f"Wan memory rendered at {tuple(rendered.shape[-2:])}, expected (60, 104)"
            )
        return {
            "target_vae_feature": rendered,
            "target_vae_alpha": alpha,
            "target_vae_ground_truth": target["vae_feature"],
        }

    def forward_step(
        self,
        chunk_data: dict[str, Any],
        state: ARRefineSpawnState | None = None,
        *,
        chunk_index: int = 0,
        render_data: dict[str, Any] | None = None,
        detach_cache: bool | None = None,
        sdpa_backend: str = "auto",
    ):
        """Run joint RGB token processing and one joint spawn/refine VAE CA call."""
        selection = None
        if state is not None and state.num_parents:
            prefix_render = self._render_prefix(state, chunk_data)
            selection = self._select_refinement_parents(
                state, chunk_data, prefix_render
            )
            spawn_selection = self._spawn_selection_from_prefix(
                chunk_data, state, prefix_render
            )
        else:
            spawn_selection = self._adaptive_spawn_selection(chunk_data, state)
        features = self._backbone_features(chunk_data)
        layer_tokens = self._prepare(features)
        should_detach_cache = bool(True) if detach_cache is None else bool(detach_cache)
        previous_refine_cache = None if state is None else state.refine_patch_cache
        (active_refine_cache, new_refine_cache) = self._build_refine_patch_caches(
            layer_tokens, previous_refine_cache, detach=should_detach_cache
        )
        refine_state_with_cache = (
            None
            if state is None
            else replace(state, refine_patch_cache=active_refine_cache)
        )
        encoded = self._encode_chunk(
            chunk_data,
            candidate_indices=None
            if spawn_selection is None
            else spawn_selection.candidate_indices,
            query_count_override=None
            if spawn_selection is None
            else spawn_selection.parent_count,
            spawn_selection=spawn_selection,
            layer_tokens=layer_tokens,
        )
        runtime = None
        if state is not None and selection is not None:
            runtime = self._prepare_refine_runtime(
                refine_state_with_cache, selection, chunk_index=chunk_index
            )

        def interleave(layer_index: int, spawn_tokens: Tensor) -> Tensor:
            if runtime is None:
                return spawn_tokens
            return self._process_joint_attention_layer(
                runtime,
                spawn_tokens,
                layer_index=layer_index,
                sdpa_backend=sdpa_backend,
            )

        cache = state.temporal_cache if state is not None else None
        (spawn_scene_tokens, local_scene_tokens, new_cache, fusion_stats) = (
            fuse_chunk_step(
                encoded["layer_tokens"],
                encoded["nearest_idx"],
                self.cross_attention,
                self.self_attention,
                scene_init_layer=int(self.conf.scene_init_layer),
                window_chunks=int(self.conf.temporal_window_chunks),
                cache=cache,
                detach_cache=should_detach_cache,
                sdpa_backend=sdpa_backend,
                post_self_layer=interleave if runtime is not None else None,
                cross_cache_token_indices=self._spawner_cross_cache_token_indices(
                    encoded["layer_tokens"]
                ),
            )
        )
        encoded["block_stats"] |= fusion_stats
        if not getattr(self, "vae_lifting_enabled", True):
            encoded["spawn_vae_attended_tokens"] = spawn_scene_tokens.new_zeros(
                *spawn_scene_tokens.shape[:2], self._vae_token_dim
            )
            if runtime is not None:
                runtime.vae_attended_tokens = runtime.refine_tokens.new_zeros(
                    *runtime.refine_tokens.shape[:2], self._vae_token_dim
                )
        else:
            vae_patches = self._encode_vae_patches(chunk_data)
            spawn_queries = torch.gather(
                vae_patches,
                1,
                encoded["nearest_idx"]
                .unsqueeze(-1)
                .expand(-1, -1, self._vae_token_dim),
            )
            if runtime is None:
                encoded["spawn_vae_attended_tokens"] = self.vae_cross_attention(
                    spawn_queries, vae_patches
                )
            else:
                if refine_state_with_cache.vae_parent_tokens is None:
                    raise RuntimeError("refiner state has no VAE parent tokens")
                refine_queries = self._gather_parents(
                    refine_state_with_cache.vae_parent_tokens, selection.parent_indices
                )
                joint_queries = torch.cat([refine_queries, spawn_queries], dim=1)
                joint_attended = self.vae_cross_attention(joint_queries, vae_patches)
                refine_count = refine_queries.shape[1]
                runtime.vae_attended_tokens = joint_attended[:, :refine_count]
                encoded["spawn_vae_attended_tokens"] = joint_attended[:, refine_count:]
        refined_state = refine_state_with_cache
        refine_stats = self._zero_refine_stats(spawn_scene_tokens)
        if runtime is not None:
            (refined_state, refine_stats) = self._apply_refiner_output(runtime)
        return self._finish_refine_spawn_step(
            encoded,
            local_scene_tokens,
            spawn_scene_tokens,
            refined_state,
            chunk_index=chunk_index,
            render_data=chunk_data if render_data is None else render_data,
            temporal_cache=new_cache,
            refine_patch_cache=new_refine_cache,
            refine_stats=refine_stats,
            selection=selection,
        )


__main_model__ = LatentMemory
