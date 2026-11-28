"""Streaming decoder adapter around the upstream ZipSplat Gaussian head."""

import torch
import torch.nn.functional as F
from einops import rearrange

from splatfactory.gaussians import Gaussians
from splatfactory.models.decoders.gaussian_head import (
    GaussianHead,
    inverse_log_transform,
)


class GaussianMemoryHead(GaussianHead):
    def decode(self, tokens: torch.Tensor) -> Gaussians:
        """Decode scene tokens without rendering.

        Keeping decoding separate lets streaming models accumulate decoded
        chunks before rendering while using exactly the released GaussianMemoryBase head.
        """
        G = self.conf.gaussians_per_token
        params = self.gaussian_head(tokens)
        gaussians = rearrange(
            params, "B N (G C) -> B (N G) C", G=G, C=self.num_params // G
        )
        clamped = gaussians[..., 0:3].clamp(min=-5.0, max=5.0)
        means = inverse_log_transform(clamped)
        scales = F.softplus(gaussians[..., 3:6] - 4.0)
        scales = scales.clamp(1e-06, 15.0)
        quats = F.normalize(gaussians[..., 6:10], dim=-1)
        opacities = gaussians[..., 10:11].sigmoid()[..., 0]
        sh_coeffs = gaussians[..., 11:]
        sh_coeffs = rearrange(
            sh_coeffs, "B N (K C) -> B N K C", K=self.num_sh_coeffs, C=3
        )
        return Gaussians.from_parameters(
            means=means,
            scales=scales,
            quats=quats,
            opacities=opacities,
            sh_coeffs=sh_coeffs,
        )
