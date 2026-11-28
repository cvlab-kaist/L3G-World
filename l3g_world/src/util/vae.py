"""Wan2.1 image anchors, independent generated chunks, and causal video encoding."""

import torch
from wan.wan_vae import Wan2_1_VAE


class VideoVAE:
    def __init__(self, checkpoint, device="cuda:0"):
        self.device = torch.device(device)
        self.vae = Wan2_1_VAE(
            vae_pth=str(checkpoint), dtype=torch.bfloat16, device=self.device
        )
        self.encoder_cache = {}

    @torch.inference_mode()
    def encode_image(self, rgb):
        latent = self.vae.encode([rgb.to(self.device).float()])[0]
        return latent.float().cpu().to(torch.bfloat16)

    @torch.inference_mode()
    def decode(self, latent):
        return (
            self.vae.decode([latent.to(self.device).float()])[0]
            .float()
            .clamp(-1, 1)
            .cpu()
        )

    @torch.inference_mode()
    def encode_stream(self, rgb, stream=0):
        model = self.vae.model
        if stream not in self.encoder_cache:
            model.clear_cache()
            self.encoder_cache[stream] = model._enc_feat_map
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            value = model.encoder(
                rgb[None].to(self.device),
                feat_cache=self.encoder_cache[stream],
                feat_idx=[0],
            )
            mean = model.conv1(value).chunk(2, dim=1)[0]
            center, invstd = self.vae.scale
            latent = (mean - center.view(1, 16, 1, 1, 1)) * invstd.view(1, 16, 1, 1, 1)
        return latent[0].float().cpu()
