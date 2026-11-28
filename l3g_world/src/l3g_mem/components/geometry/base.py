# Copyright (c) 2026 L3G-World Authors.
# Adapted from ZipSplat (Apache-2.0); see NOTICE and l3g_world/external/gaussian/LICENSE.
"""Gaussian decoder, image features, and query clustering adapted from ZipSplat."""

import torch
from einops import rearrange
from torch import Tensor, nn
from splatfactory import get_logger
from splatfactory.geometry.utils import hard_kmeans_chunked
from splatfactory.models import BaseModel
from splatfactory.models.encoders.dav3_encoder import DAV3Encoder
from splatfactory.models.modules import patch_embed, transformer_block

logger = get_logger(__name__)


class GaussianMemoryBase(BaseModel):
    """Feed-forward 3DGS model."""

    default_conf = {
        "backbone": {
            "vit_name": "vitg",
            "embed_dim": 1536,
            "out_layers": [19, 29, 39],
            "alt_start": 13,
            "qknorm_start": 13,
            "rope_start": 13,
            "cat_token": True,
            "with_camera_enc": True,
        },
        "img_size": 252,
        "img_height": 252,
        "img_width": 252,
        "eval_use_priors": False,
        "clustering_layer": 0,
        "scene_init_layer": 0,
        "num_heads": 24,
        "mlp_ratio": 4.0,
        "fuse_layer_scale": 0.01,
        "query_sample_ratio": [1.0, 1.0],
        "query_scale_with_views": 0.5,
        "knn": {"init_mode": "uniform", "chunk_size": 2048, "n_iters": 5},
        "token_selection_mode": "kmeans",
        "with_color_skip": True,
        "color_skip_dim": 128,
        "return_attention": True,
        "skip_head_render": False,
        "gaussians_per_prototype": 32,
        "gaussian_head": {
            "sh_degree": 1,
            "random_background": False,
            "coupled_init": True,
        },
    }
    required_data_keys = ["context"]

    def _init(self, conf):
        self._setup_backbone(conf)
        self.query_sample_ratio = list(conf.query_sample_ratio)
        self.query_count_override: int | None = None
        self.eval_query_count_override: int | None = None
        assert 0 <= conf.clustering_layer < self.num_layers, (
            f"clustering_layer={conf.clustering_layer} out of range [0, {self.num_layers})"
        )
        assert 0 <= conf.scene_init_layer < self.num_layers, (
            f"scene_init_layer={conf.scene_init_layer} out of range [0, {self.num_layers})"
        )
        self._setup_fuse(conf, self.embed_dim, self.num_layers)
        self._setup_attention(conf, self.embed_dim, self.num_layers)
        self._setup_color(conf, self.embed_dim)
        self._setup_head(conf, self.embed_dim)
        tokens_per_view = (
            int(conf.img_height)
            // self.patch_size
            * (int(conf.img_width) // self.patch_size)
        )
        gs_per_view_min = int(
            tokens_per_view * conf.query_sample_ratio[0] * conf.gaussians_per_prototype
        )
        gs_per_view_max = int(
            tokens_per_view * conf.query_sample_ratio[1] * conf.gaussians_per_prototype
        )
        logger.info(
            f"GaussianMemoryBase: tokens/view={tokens_per_view}, gaussians/view={gs_per_view_min}-{gs_per_view_max} (ratio {conf.query_sample_ratio[0]}-{conf.query_sample_ratio[1]} x {conf.gaussians_per_prototype})"
        )
        logger.info(
            f"  clustering_layer={conf.clustering_layer}, scene_init_layer={conf.scene_init_layer}, fuse_layer_scale={conf.fuse_layer_scale}"
        )

    def _setup_backbone(self, conf):
        self.backbone = DAV3Encoder(conf.backbone)
        self.embed_dim = self.backbone.embed_dim
        self.num_layers = len(conf.backbone.out_layers)
        self.patch_size = self.backbone.backbone.patch_size

    def _setup_fuse(self, conf, embed_dim, num_layers):
        self.pre_norm_local = nn.ModuleList(
            [nn.LayerNorm(embed_dim) for _ in range(num_layers)]
        )
        self.pre_norm_global = nn.ModuleList(
            [nn.LayerNorm(embed_dim) for _ in range(num_layers)]
        )
        self.downscale = nn.ModuleList(
            [nn.Linear(2 * embed_dim, embed_dim) for _ in range(num_layers)]
        )

    def _setup_attention(self, conf, embed_dim, num_layers):
        self.cross_attention = nn.ModuleList(
            [
                transformer_block.CrossAttentionBlock(
                    dim=embed_dim,
                    num_heads=conf.num_heads,
                    mlp_ratio=conf.mlp_ratio,
                    qk_norm=True,
                    attn_mode="softmax",
                    init_values=conf.fuse_layer_scale,
                )
                for _ in range(num_layers)
            ]
        )
        self.self_attention = nn.ModuleList(
            [
                transformer_block.SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=conf.num_heads,
                    mlp_ratio=conf.mlp_ratio,
                    qk_norm=True,
                    init_values=conf.fuse_layer_scale,
                )
                for _ in range(num_layers)
            ]
        )

    def _setup_color(self, conf, embed_dim):
        self.color_embed = None
        self.color_cross_attention = None
        if not conf.with_color_skip:
            return
        self.color_embed = patch_embed.PatchEmbed(
            img_size=conf.img_size,
            patch_size=self.patch_size,
            in_chans=3,
            embed_dim=conf.color_skip_dim,
        )
        logger.info("GaussianMemoryBase: using PatchEmbed for color skip.")
        self.color_cross_attention = transformer_block.CrossAttentionBlock(
            dim=conf.color_skip_dim,
            num_heads=max(1, conf.color_skip_dim // 64),
            mlp_ratio=1.0,
            qk_norm=True,
            init_values=conf.fuse_layer_scale,
        )

    def _setup_head(self, conf, embed_dim):
        from l3g_world.src.l3g_mem.components.geometry.gaussian_decoder import (
            GaussianMemoryHead,
        )

        head_dim = embed_dim + (conf.color_skip_dim if conf.with_color_skip else 0)
        self.gaussian_head = GaussianMemoryHead(
            {
                "embed_dim": head_dim,
                "gaussians_per_token": conf.gaussians_per_prototype,
                **conf.gaussian_head,
            }
        )
        if conf.skip_head_render:
            self.gaussian_head._render_results = lambda *a, **k: {}

    def _backbone_features(self, data):
        """Extract per-layer features from DAV3Encoder. Returns list where index 0 = deepest layer."""
        backbone_data = {"image": data["context"]["image"]}
        if self.backbone.conf.with_camera_enc:
            use_priors = self.conf.eval_use_priors
            if (
                use_priors
                and "pose" in data["context"]
                and ("camera" in data["context"])
            ):
                backbone_data["use_priors"] = True
                backbone_data["pose"] = data["context"]["pose"].Rt
                backbone_data["camera"] = data["context"]["camera"].K
        tokens = self.backbone(backbone_data)["feats"]
        return [t[0] for t in tokens[::-1]]

    def _prepare(self, features):
        """Per-layer prep: pre_norm + downscale + fuse_skip residual.

        Returns a list of [B, V, T, D] tensors, one per backbone layer, in the same order
        as `features` (index 0 = deepest = scene_init_layer default).
        """
        D = self.embed_dim
        layer_tokens = []
        for l in range(self.num_layers):
            raw = features[l]
            local = self.pre_norm_local[l](raw[..., :D])
            global_ = self.pre_norm_global[l](raw[..., D:])
            cat_feat = torch.cat([local, global_], dim=-1)
            down = self.downscale[l](cat_feat)
            tok = down + (local + global_) / 2
            layer_tokens.append(tok)
        return layer_tokens

    def _assign_to_centroids(self, tokens_flat, nearest_idx):
        """One-pass nearest-centroid assignment for non-kmeans selection modes.

        For stride/random, after selecting K token indices we still need a [B, V*T]
        assignment vector (used for token-coloring viz). We use a single argmin over
        cdist(tokens, tokens[nearest_idx]) - i.e., the first iteration of kmeans
        starting from the chosen centroids.
        """
        (B, _VT, D) = tokens_flat.shape
        with torch.no_grad():
            centroids = torch.gather(
                tokens_flat, 1, nearest_idx.unsqueeze(-1).expand(-1, -1, D)
            )
            dists = torch.cdist(tokens_flat, centroids)
            assignments = dists.argmin(dim=-1)
        return assignments

    def _cluster(
        self,
        layer_tokens,
        candidate_indices: Tensor | None = None,
        query_count_override: int | None = None,
    ):
        """Select K token indices on `clustering_layer` per `token_selection_mode`.

        Returns (nearest_idx [B, K], assignments [B, V*T]). At r=1.0 (identity) both
        equal arange(V*T). For mode=kmeans, hard_kmeans_chunked produces both. For
        mode=stride/random, K indices are picked deterministically/uniformly and
        assignments come from a single nearest-centroid pass.  When
        ``candidate_indices`` is supplied, representatives are selected only
        from that per-batch subset while assignments still cover every patch.
        """
        tokens = layer_tokens[self.conf.clustering_layer]
        (B, V, T, D) = tokens.shape
        tokens_flat = rearrange(tokens, "B V T D -> B (V T) D")
        VT = V * T
        restricted_candidates = candidate_indices is not None
        if candidate_indices is None:
            candidate_indices = torch.arange(VT, device=tokens.device)[None].expand(
                B, -1
            )
        else:
            candidate_indices = candidate_indices.to(
                device=tokens.device, dtype=torch.long
            )
            if candidate_indices.ndim != 2 or candidate_indices.shape[0] != B:
                raise ValueError("candidate_indices must be [B,C]")
            if candidate_indices.shape[1] == 0:
                raise ValueError("candidate_indices cannot be empty")
            if int(candidate_indices.min()) < 0 or int(candidate_indices.max()) >= VT:
                raise ValueError("candidate_indices contain an out-of-range patch")
        candidate_count = int(candidate_indices.shape[1])
        candidate_tokens = torch.gather(
            tokens_flat, 1, candidate_indices.unsqueeze(-1).expand(-1, -1, D)
        )
        count_override = query_count_override
        if count_override is None:
            count_override = self.eval_query_count_override
        if count_override is not None:
            num_queries = max(1, min(candidate_count, int(count_override)))
        else:
            (ratio_min, ratio_max) = self.query_sample_ratio
            if self.conf.query_scale_with_views > 0:
                ratio_min = min(
                    ratio_min, ratio_min * (2 / V) ** self.conf.query_scale_with_views
                )
            ratio = ratio_max
            num_queries = max(1, min(candidate_count, int(VT * ratio)))
        if num_queries >= candidate_count:
            nearest_idx = candidate_indices.contiguous()
            full_identity = torch.arange(VT, device=tokens.device)[None].expand(B, -1)
            if candidate_count == VT and torch.equal(nearest_idx, full_identity):
                return (nearest_idx, nearest_idx)
            assignments = self._assign_to_centroids(tokens_flat, nearest_idx)
            return (nearest_idx, assignments)
        mode = self.conf.token_selection_mode
        if mode == "kmeans":
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                (_, nearest_idx, assignments) = hard_kmeans_chunked(
                    candidate_tokens,
                    num_queries,
                    n_iters=self.conf.knn.n_iters,
                    chunk_size=self.conf.knn.chunk_size,
                    init_mode=self.conf.knn.init_mode,
                )
            if not restricted_candidates:
                return (nearest_idx, assignments)
            nearest_idx = torch.gather(candidate_indices, 1, nearest_idx)
            assignments = self._assign_to_centroids(tokens_flat, nearest_idx)
            return (nearest_idx, assignments)
        if mode == "stride":
            idx_1d = (
                torch.linspace(
                    0, candidate_count - 1, num_queries, device=tokens.device
                )
                .round()
                .long()
            )
            nearest_idx = candidate_indices[:, idx_1d].contiguous()
            assignments = self._assign_to_centroids(tokens_flat, nearest_idx)
            return (nearest_idx, assignments)
        if mode == "random":
            local_idx = torch.stack(
                [
                    torch.randperm(candidate_count, device=tokens.device)[:num_queries]
                    for _ in range(B)
                ]
            )
            nearest_idx = torch.gather(candidate_indices, 1, local_idx)
            assignments = self._assign_to_centroids(tokens_flat, nearest_idx)
            return (nearest_idx, assignments)
        raise ValueError(
            f"Unknown token_selection_mode: {mode!r}. Supported: kmeans, stride, random."
        )

    def _fuse(self, features):
        """Main geometry fusion with layer-specific queries.

        Returns dict with:
          - scene_tokens: [B, K, D] final geometry stream
          - nearest_idx: [B, K] cluster indices for downstream reuse (color CA, viz)
          - assignments: [B, V*T] full per-token assignments (for token-coloring viz)
          - attention: list of per-layer attention weights (or None)
          - block_stats: dict of per-block residual contribution ratios for monitoring
        """
        layer_tokens = self._prepare(features)
        (nearest_idx, assignments) = self._cluster(layer_tokens)
        D = self.embed_dim
        init_flat = rearrange(
            layer_tokens[self.conf.scene_init_layer], "B V T D -> B (V T) D"
        )
        scene_tokens = torch.gather(
            init_flat, 1, nearest_idx.unsqueeze(-1).expand(-1, -1, D)
        )
        return_attn = self.conf.return_attention
        attn_weights = [] if return_attn else None
        block_stats = {}
        for l in range(self.num_layers):
            keys_l = rearrange(layer_tokens[l], "B V T D -> B (V T) D")
            queries_l = torch.gather(
                keys_l, 1, nearest_idx.unsqueeze(-1).expand(-1, -1, D)
            )
            if return_attn:
                (update, attn) = self.cross_attention[l](
                    queries_l, keys_l, return_delta=True, return_attention=True
                )
                attn_weights.append(attn)
            else:
                update = self.cross_attention[l](queries_l, keys_l, return_delta=True)
            with torch.no_grad():
                block_stats[f"ca_{l}_delta_ratio"] = update.detach().norm(
                    dim=-1
                ).mean() / scene_tokens.detach().norm(dim=-1).mean().clamp(min=1e-08)
            scene_tokens = scene_tokens + update
            with torch.no_grad():
                pre_sa_norm = scene_tokens.detach().norm(dim=-1).mean()
            pre_sa = scene_tokens
            scene_tokens = self.self_attention[l](scene_tokens)
            with torch.no_grad():
                block_stats[f"sa_{l}_update_ratio"] = (
                    scene_tokens - pre_sa
                ).detach().norm(dim=-1).mean() / pre_sa_norm.clamp(min=1e-08)
        return {
            "scene_tokens": scene_tokens,
            "attention": attn_weights,
            "nearest_idx": nearest_idx,
            "assignments": assignments,
            "block_stats": block_stats,
        }

    def _ca_delta_step(self, l, queries_l, keys_l):
        """Checkpointable wrapper for a single CA delta pass."""
        return self.cross_attention[l](queries_l, keys_l, return_delta=True)
