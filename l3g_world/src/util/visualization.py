"""Display latent features with a fixed principal-component color mapping."""

import torch
import torch.nn.functional as F


class FeaturePCA:
    def __init__(self, features):
        values = features.detach().float().cpu().reshape(-1, 16)
        values = values[:: max(1, len(values) // 10000)]
        self.mean = values.mean(0)
        _, vectors = torch.linalg.eigh((values - self.mean).T @ (values - self.mean))
        self.basis = vectors[:, -3:]
        projected = (values - self.mean) @ self.basis
        self.low = torch.quantile(projected, 0.01, dim=0)
        self.high = torch.quantile(projected, 0.99, dim=0)

    def render(self, features):
        values = features.detach().float().cpu().permute(1, 2, 0)
        colors = ((values - self.mean) @ self.basis - self.low) / (
            self.high - self.low
        ).clamp_min(1e-5)
        colors = F.interpolate(
            colors.permute(2, 0, 1)[None],
            (480, 832),
            mode="bilinear",
            align_corners=False,
        )
        return colors[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().numpy()
