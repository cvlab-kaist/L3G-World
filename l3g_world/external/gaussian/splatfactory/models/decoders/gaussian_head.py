# Modified by the L3G-World authors for inference.
"""Gaussian parameter decoding and RGB rendering."""

from typing import Any
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from splatfactory import get_logger
from splatfactory.gaussians import Gaussians
from splatfactory.models import BaseModel
from splatfactory.models.modules import transformer_block

logger = get_logger(__name__)


def inverse_log_transform(y, positive: bool = False) -> torch.Tensor:
    """Apply inverse log transform: sign(y) * (exp(|y|) - 1)."""
    sign = torch.sign(y) if not positive else torch.ones_like(y)
    return sign * torch.expm1(torch.abs(y))


class GaussianHead(BaseModel):
    default_conf = {
        "embed_dim": 512,
        "gaussians_per_token": 32,
        "sh_degree": 1,
        "random_background": True,
        "coupled_init": True,
        "max_scale": 1.0,
        "min_scale": 1e-06,
        "init_position_z_bias": None,
        "init_scale_bias": None,
        "init_opacity_bias": None,
    }
    required_data_keys = ["tokens"]

    def _init(self, conf: dict[str, Any]):
        self.num_sh_coeffs = (conf.sh_degree + 1) ** 2
        self.num_params = conf.gaussians_per_token * (
            3 + 3 + 4 + 1 + self.num_sh_coeffs * 3
        )
        hidden_dim = 2 * conf.embed_dim
        out_dim = conf.embed_dim
        self.gaussian_head = nn.Sequential(
            transformer_block.Mlp(
                in_features=conf.embed_dim,
                hidden_features=hidden_dim,
                out_features=out_dim,
            ),
            nn.Linear(out_dim, self.num_params),
        )
        self._init_linear_layers()

    def _get_init_biases(self) -> tuple[float, float, float]:
        """Return (scale_bias, position_z_bias, opacity_bias) with config overrides applied."""
        c = self.conf
        scale_bias = c.init_scale_bias if c.init_scale_bias is not None else 0.5
        pos_z_bias = (
            c.init_position_z_bias if c.init_position_z_bias is not None else 0.5
        )
        opacity_bias = c.init_opacity_bias if c.init_opacity_bias is not None else -1.5
        return (scale_bias, pos_z_bias, opacity_bias)

    def _init_linear_layers(self):
        linear = self.gaussian_head[-1]
        params_per_gaussian = self.num_params // self.conf.gaussians_per_token
        (scale_bias, pos_z_bias, opacity_bias) = self._get_init_biases()
        if self.conf.coupled_init:
            linear_in = linear.in_features
            template_weight = torch.randn(params_per_gaussian, linear_in) * 0.02
            template_bias = torch.zeros(params_per_gaussian)
            template_bias[3:6] = scale_bias
            template_bias[2] = pos_z_bias
            template_bias[10] = opacity_bias
            with torch.no_grad():
                for g in range(self.conf.gaussians_per_token):
                    s = g * params_per_gaussian
                    e = s + params_per_gaussian
                    linear.weight.data[s:e] = template_weight
                    linear.bias.data[s:e] = template_bias
            return
        with torch.no_grad():
            for g in range(self.conf.gaussians_per_token):
                offset = g * params_per_gaussian
                linear.bias.data[offset + 3 : offset + 6].fill_(scale_bias)
                linear.bias.data[offset + 2].fill_(pos_z_bias)
                linear.bias.data[offset + 10].fill_(opacity_bias)

    def _render_view_pair(
        self, scenes: Gaussians, data: dict[str, Any], prefix: str
    ) -> tuple[dict[str, Any], float]:
        """Render RGB and depth for a view, returning results and activated mask."""
        if "pose" not in data or "camera" not in data:
            B = data["image"].shape[0]
            activated = torch.zeros(B, scenes.num_gaussians, device=scenes.means.device)
            return ({}, activated)
        B = data["image"].shape[0]
        rgbd_results = scenes.render_view(
            data["camera"], data["pose"], rendering_mode="RGB+D"
        )
        (rgb, depth) = rgbd_results["rendering"].split([3, 1], dim=2)
        results = {f"{prefix}_rgb": rgb, f"{prefix}_depth": depth[..., 0, :, :]}
        activated = torch.zeros(B, scenes.num_gaussians, device=scenes.means.device)
        if "activated" in rgbd_results.get("info", {}):
            activated = rgbd_results["info"]["activated"].any(dim=1).float().detach()
        elif not getattr(self, "_warned_no_activated", False):
            self._warned_no_activated = True
            logger.warning(
                "Renderer returned no 'activated' mask - this likely means an incompatible gsplat version. Falling back to an empty mask (detach_activated_gaussians becomes a no-op)."
            )
        return (results, activated)

    def _render_results(
        self, scenes: Gaussians, data: dict[str, Any]
    ) -> dict[str, Any]:
        """Render context and target views from the gaussian scene."""
        results = {}
        B = data["context"]["image"].shape[0]
        activated = torch.zeros(B, scenes.num_gaussians, device=scenes.means.device)
        (context_results, context_activated) = self._render_view_pair(
            scenes, data["context"], "context"
        )
        results |= context_results
        activated += context_activated
        if "target" not in data:
            results["activated_gaussians"] = (activated > 0).float()
            return results
        (target_results, target_activated) = self._render_view_pair(
            scenes, data["target"], "target"
        )
        results |= target_results
        activated += target_activated
        results["activated_gaussians"] = (activated > 0).float()
        return results

    def _forward(self, data: dict[str, Any]) -> dict[str, Any]:
        """Forward pass through the gaussian head and rendering of views."""
        G = self.conf.gaussians_per_token

        params = self.gaussian_head(data["tokens"])  # [B, N, num_params]

        # Compute means
        gaussians = rearrange(
            params, "B N (G C) -> B (N G) C", G=G, C=self.num_params // G
        )
        clamped = gaussians[..., 0:3].clamp(min=-5.0, max=5.0)
        means = inverse_log_transform(clamped)

        # Extract and activate remaining parameters
        # Scale parameterization: softplus(x - 4)
        scales = F.softplus(gaussians[..., 3:6] - 4.0)
        scales = scales.clamp(1e-6, 15.0)
        quats = F.normalize(gaussians[..., 6:10], dim=-1)
        opacities = gaussians[..., 10:11].sigmoid()[..., 0]
        sh_coeffs = gaussians[..., 11:]
        sh_coeffs = rearrange(
            sh_coeffs, "B N (K C) -> B N K C", K=self.num_sh_coeffs, C=3
        )

        # Create gaussian scenes
        scenes = Gaussians.from_parameters(
            means=means,
            scales=scales,
            quats=quats,
            opacities=opacities,
            sh_coeffs=sh_coeffs,
        )

        return self._render_results(scenes, data) | {"gaussians": scenes}
