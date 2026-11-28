# Copyright (c) 2026 L3G-World Authors.
# See NOTICE for the retained ZipSplat attribution and license.
"""Wan feature head for GaussianMemoryBase Gaussians, view-independent by default.

The default predicts one direct 16-D value per Gaussian (no SH). Optional
feature SH degrees remain available for ablations and are evaluated before the
N-D gsplat rasterizer.
"""

from __future__ import annotations
from typing import Any
import torch
import torch.nn.functional as F
from einops import rearrange
from gsplat.rendering import rasterization
from torch import Tensor, nn
from splatfactory.gaussians import Gaussians
from splatfactory.models import BaseModel
from splatfactory.models.modules import transformer_block

_SH_C0 = 0.28209479177387814
_SH_C1 = 0.4886025119029199
_SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)


def evaluate_feature_sh(
    coefficients: Tensor, means: Tensor, camera_centers: Tensor, degree: int
) -> Tensor:
    """Evaluate arbitrary-channel real SH without RGB's ``+0.5`` activation.

    Args:
        coefficients: ``[G, (degree+1)^2, C]`` feature coefficients.
        means: ``[G, 3]`` Gaussian centers in the shared world frame.
        camera_centers: ``[V, 3]`` camera centers in that frame.
        degree: ``-1`` for direct view-independent features, otherwise SH
            degree 0, 1, or 2.

    Returns:
        Camera-dependent features with shape ``[V, G, C]``.
    """
    if degree not in (-1, 0, 1, 2):
        raise ValueError("Wan features support no-SH (-1) or SH degree 0, 1, or 2")
    expected = 1 if degree == -1 else (degree + 1) ** 2
    if coefficients.ndim != 3 or coefficients.shape[1] != expected:
        raise ValueError(
            f"feature SH coefficients must be [G,{expected},C], got {tuple(coefficients.shape)}"
        )
    if means.shape != (coefficients.shape[0], 3):
        raise ValueError("means do not match feature SH coefficients")
    if camera_centers.ndim != 2 or camera_centers.shape[-1] != 3:
        raise ValueError("camera_centers must be [V,3]")
    if degree == -1:
        return coefficients[None, :, 0].expand(camera_centers.shape[0], -1, -1)
    directions = F.normalize(means[None] - camera_centers[:, None], dim=-1, eps=1e-08)
    (x, y, z) = directions.unbind(-1)
    coeff = coefficients[None]
    output = (_SH_C0 * coeff[:, :, 0]).expand(camera_centers.shape[0], -1, -1)
    if degree >= 1:
        output = (
            output
            - _SH_C1 * y[..., None] * coeff[:, :, 1]
            + _SH_C1 * z[..., None] * coeff[:, :, 2]
            - _SH_C1 * x[..., None] * coeff[:, :, 3]
        )
    if degree >= 2:
        (xx, yy, zz) = (x * x, y * y, z * z)
        output = (
            output
            + _SH_C2[0] * (x * y)[..., None] * coeff[:, :, 4]
            + _SH_C2[1] * (y * z)[..., None] * coeff[:, :, 5]
            + _SH_C2[2] * (2.0 * zz - xx - yy)[..., None] * coeff[:, :, 6]
            + _SH_C2[3] * (x * z)[..., None] * coeff[:, :, 7]
            + _SH_C2[4] * (xx - yy)[..., None] * coeff[:, :, 8]
        )
    return output


class GaussianWanSHFeatureHead(BaseModel):
    """Render the Gaussian memory directly in VAE latent space."""

    default_conf = {
        "embed_dim": 128,
        "hidden_dim": 256,
        "gaussians_per_token": 32,
        "vae_feature_dim": 16,
        "feature_sh_degree": -1,
        "detach_geometry": True,
    }
    required_data_keys = ["tokens", "gaussians"]

    def _init(self, conf):
        if int(conf.vae_feature_dim) != 16:
            raise ValueError("Gaussian VAE features must have 16 channels")
        self.num_feature_coefficients = (
            1
            if int(conf.feature_sh_degree) == -1
            else (int(conf.feature_sh_degree) + 1) ** 2
        )
        output_width = (
            int(conf.gaussians_per_token)
            * self.num_feature_coefficients
            * int(conf.vae_feature_dim)
        )
        self.feature_decoder = nn.Sequential(
            transformer_block.Mlp(
                in_features=int(conf.embed_dim),
                hidden_features=int(conf.hidden_dim),
                out_features=int(conf.embed_dim),
            ),
            nn.Linear(int(conf.embed_dim), output_width),
        )

    def _render_vae_features(
        self,
        scenes: Gaussians,
        coefficients: Tensor,
        cameras,
        poses,
        target_images: Tensor,
        target_features: Tensor,
    ) -> tuple[Tensor, Tensor]:
        (batch, views, channels, latent_h, latent_w) = target_features.shape
        if coefficients.shape != (
            batch,
            scenes.num_gaussians,
            self.num_feature_coefficients,
            channels,
        ):
            raise ValueError("feature SH/Gaussian ordering contract failed")
        (image_h, image_w) = target_images.shape[-2:]
        image_scale = cameras.data_.new_tensor(
            [float(latent_w) / float(image_w), float(latent_h) / float(image_h)]
        )
        scaled_cameras = cameras.scale(image_scale)
        (rendered_batches, alpha_batches) = ([], [])
        for batch_index in range(batch):
            geometry = scenes[batch_index]
            means = (
                geometry.means.detach() if self.conf.detach_geometry else geometry.means
            )
            quats = (
                geometry.quats.detach() if self.conf.detach_geometry else geometry.quats
            )
            scales = (
                geometry.scales.detach()
                if self.conf.detach_geometry
                else geometry.scales
            )
            opacities = (
                geometry.opacities.detach()
                if self.conf.detach_geometry
                else geometry.opacities
            )
            colors = evaluate_feature_sh(
                coefficients[batch_index],
                means,
                poses[batch_index].t.detach(),
                int(self.conf.feature_sh_degree),
            )
            (rendering, alphas, _info) = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=poses[batch_index].Rt_inv,
                Ks=scaled_cameras[batch_index].K,
                width=int(latent_w),
                height=int(latent_h),
                render_mode="RGB",
                packed=False,
            )
            rendered_batches.append(rearrange(rendering, "V H W C -> V C H W"))
            alpha_batches.append(rearrange(alphas, "V H W C -> V C H W"))
        return (torch.stack(rendered_batches), torch.stack(alpha_batches))

    def _forward(self, data: dict[str, Any]) -> dict[str, Any]:
        scenes: Gaussians = data["gaussians"]
        decoded = self.feature_decoder(data["tokens"])
        coefficients = rearrange(
            decoded,
            "B K (G S C) -> B (K G) S C",
            G=int(self.conf.gaussians_per_token),
            S=self.num_feature_coefficients,
            C=int(self.conf.vae_feature_dim),
        )
        if coefficients.shape[1] != scenes.num_gaussians:
            raise RuntimeError("Wan feature SH/Gaussian child order changed")
        result: dict[str, Any] = {
            "gaussian_vae_sh_coeffs": coefficients,
            "gaussian_vae_features": coefficients[:, :, 0],
        }
        if "target" not in data:
            return result
        target = data["target"]
        (rendered, alphas) = self._render_vae_features(
            scenes,
            coefficients,
            target["camera"],
            target["pose"],
            target["image"],
            target["vae_feature"],
        )
        result["target_vae_feature"] = rendered
        result["target_vae_alpha"] = alphas
        return result


__main_model__ = GaussianWanSHFeatureHead
