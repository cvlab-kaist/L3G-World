"""Camera-conditioning helpers for UCPE and Plucker-ray teacher adapters.

UCPE's centered UCM pinhole policy uses fx/FOV and xi=0. DL3DV principal-point
offsets and Brown distortion are not represented by that upstream policy.
All cameras share the target-first-camera gauge; translation remains in metres.

The Plucker path retains the full pinhole intrinsics after the same centered
ImageOps.fit preprocessing used for the RGB/VAE inputs.  Both paths remain here
so existing UCPE checkpoints stay loadable while newer Plucker checkpoints can
be evaluated by the same DL3DV, RE10K and WorldScore entry points.
"""

import torch

from ucpe.camera_control import (
    compute_fov_from_fx_xi,
    compute_up_lat_map,
    ucm_unproject_grid_fov,
    world_to_ray_mats,
)


@torch.no_grad()
def camera_inputs(c2w, intrinsics, source_hw, anchor_c2w, height, width):
    device = c2w.device
    # Keep geometry outside bf16 autocast, as in upstream preprocessing.
    with torch.autocast(device.type, enabled=False):
        poses = torch.linalg.inv(anchor_c2w.float())[:, None] @ c2w.float()
        b, t = poses.shape[:2]
        source_hw = source_hw.float()
        # ImageOps.fit uses a centered crop then uniform resize, matching VAE preprocessing.
        resize = torch.maximum(width / source_hw[:, 1], height / source_hw[:, 0])
        fx = intrinsics[..., 0, 0].float() * resize[:, None]
        fov = compute_fov_from_fx_xi(fx.flatten(), 0.0, width, device=device)
        xi = torch.zeros_like(fov)
        ph, pw = height // 16, width // 16
        rays = ucm_unproject_grid_fov(fov, xi, ph, pw, device=device)
        # Fold time into batch: upstream helpers assume shared intrinsics over time.
        viewmats = world_to_ray_mats(rays, poses.reshape(b * t, 1, 4, 4)).reshape(
            b, t * ph * pw, 4, 4
        )
        # Upstream project_ucm_points only broadcasts a single FOV correctly.
        # Invoke its unchanged implementation per frame for varying DL3DV intrinsics.
        maps = []
        rotations = poses[..., :3, :3].reshape(b * t, 1, 3, 3)
        for i in range(b * t):
            up, latitude = compute_up_lat_map(
                rotations[i : i + 1],
                fov[i : i + 1],
                xi[i : i + 1],
                ph,
                pw,
                device=device,
            )
            maps.append(torch.cat([up, latitude], dim=-1))
        cam_emb = torch.cat(maps, dim=0).reshape(b, t * ph * pw, 3)
        if not torch.isfinite(viewmats).all() or not torch.isfinite(cam_emb).all():
            raise ValueError("Non-finite UCPE camera conditioning")
        return {"viewmats": viewmats, "cam_emb": cam_emb}


def adjust_intrinsics(intrinsics, source_hw, height, width):
    """Convert source-pixel K to K after uniform resize and centered crop."""
    k = intrinsics.clone().float()
    batch = k.shape[0]
    source_h = source_hw[:, 0].float().view(batch, 1)
    source_w = source_hw[:, 1].float().view(batch, 1)
    scale = torch.maximum(width / source_w, height / source_h)
    k[..., :2, :] = k[..., :2, :] * scale.view(batch, 1, 1, 1)
    k[..., 0, 2] = k[..., 0, 2] - (source_w * scale - width) / 2
    k[..., 1, 2] = k[..., 1, 2] - (source_h * scale - height) / 2
    return k


@torch.no_grad()
def plucker_tokens(c2w, intrinsics, source_hw, anchor_c2w, height, width, patch=16):
    """Build one flattened Plucker-ray patch for every Cosmos spatial token.

    Inputs are metric OpenCV c2w poses and source-pixel intrinsics.  The result
    has shape ``[B, F, H/patch, W/patch, 6*patch*patch]`` and uses the target
    chunk's first camera as the shared gauge.
    """
    device = c2w.device
    with torch.autocast(device.type, enabled=False):
        k = adjust_intrinsics(intrinsics, source_hw, height, width)
        poses = torch.linalg.inv(anchor_c2w.float())[:, None] @ c2w.float()
        batch, frames = poses.shape[:2]
        ys = torch.arange(height, device=device, dtype=torch.float32) + 0.5
        xs = torch.arange(width, device=device, dtype=torch.float32) + 0.5
        vv, uu = torch.meshgrid(ys, xs, indexing="ij")
        pixels = torch.stack([uu, vv, torch.ones_like(uu)], 0).reshape(3, -1)
        directions = torch.linalg.inv(k) @ pixels
        directions = directions / directions.norm(dim=2, keepdim=True).clamp_min(1e-8)
        directions = poses[..., :3, :3] @ directions
        origins = poses[..., :3, 3]
        moments = torch.cross(
            origins[..., None].expand_as(directions), directions, dim=2
        )
        rays = torch.cat([directions, moments], dim=2).reshape(
            batch,
            frames,
            6,
            height // patch,
            patch,
            width // patch,
            patch,
        )
        tokens = rays.permute(0, 1, 3, 5, 4, 6, 2).reshape(
            batch,
            frames,
            height // patch,
            width // patch,
            patch * patch * 6,
        )
        if not torch.isfinite(tokens).all():
            raise ValueError("Non-finite Plucker camera conditioning")
        return tokens
