"""Shared native seed reconstruction for trajectory design and generation."""

import numpy as np
import torch

from l3g_world.src.l3g_mem.runtime import GaussianMemory
from l3g_world.src.util.checkpoints import CONFIG_DIR
from l3g_world.src.util.vae import VideoVAE


@torch.inference_mode()
def initialize_seed(
    image,
    intrinsics,
    assets,
    *,
    device="cuda:0",
    seed=0,
    min_gaussians=1024,
    seed_gaussians=10240,
    retrieval_tokens=2048,
    reset_rng=True,
    config_dir=CONFIG_DIR,
):
    torch.cuda.set_device(device)
    if reset_rng:
        torch.manual_seed(seed)
    vae = VideoVAE(assets / "Wan2.1_VAE.pth", device)
    memory = GaussianMemory(
        assets / "L3G-Mem.pt",
        config_dir / "L3G-Mem.yaml",
        device=device,
        min_gaussians=min_gaussians,
        max_gaussians=seed_gaussians,
        retrieval_tokens=retrieval_tokens,
    )
    rgb = (
        torch.from_numpy(np.array(image))
        .permute(2, 0, 1)[:, None]
        .float()
        .div(127.5)
        .sub(1)
    )
    latent = vae.encode_image(rgb)
    if reset_rng:
        torch.manual_seed(seed)
    memory.update(np.eye(4)[None], np.asarray(intrinsics)[None], [0], latent, rgb)
    return memory, vae, latent
