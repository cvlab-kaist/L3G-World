"""Camera adapter for the unmodified UCPE relray_absmap operators.

UCPE's centered UCM pinhole policy uses fx/FOV and xi=0. Principal-point
offsets and Brown distortion are not represented by that upstream policy.
All cameras share the target-first-camera gauge; metric translation is
multiplied by ``translation_scale`` before entering PRoPE.
"""

import torch

from ucpe.camera_control import (
    compute_fov_from_fx_xi,
    compute_up_lat_map,
    ucm_unproject_grid_fov,
    world_to_ray_mats,
)


@torch.no_grad()
def camera_inputs(
    c2w,
    intrinsics,
    source_hw,
    anchor_c2w,
    height,
    width,
    translation_scale=1.0,
):
    """Build UCPE tensors using the exact training-time camera contract."""
    device = c2w.device
    with torch.autocast(device.type, enabled=False):
        poses = torch.linalg.inv(anchor_c2w.float())[:, None] @ c2w.float()
        poses[..., :3, 3] *= translation_scale
        b, t = poses.shape[:2]
        source_hw = source_hw.float()
        resize = torch.maximum(width / source_hw[:, 1], height / source_hw[:, 0])
        fx = intrinsics[..., 0, 0].float() * resize[:, None]
        fov = compute_fov_from_fx_xi(fx.flatten(), 0.0, width, device=device)
        xi = torch.zeros_like(fov)
        ph, pw = height // 16, width // 16
        rays = ucm_unproject_grid_fov(fov, xi, ph, pw, device=device)
        viewmats = world_to_ray_mats(
            rays,
            poses.reshape(b * t, 1, 4, 4),
        ).reshape(b, t * ph * pw, 4, 4)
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
