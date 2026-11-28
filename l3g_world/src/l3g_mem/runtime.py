"""Persistent L3G-Mem state, memory write, and direct latent readout."""

from pathlib import Path

import numpy as np
from omegaconf import OmegaConf, read_write
import torch
import torch.nn.functional as F

from splatfactory.gaussians import Gaussians
from splatfactory.geometry import Camera, Pose
from l3g_world.src.l3g_mem import get_model
from splatfactory.datasets.utils import workers
from splatfactory.utils import mappings
from l3g_world.src.util.checkpoints import (
    load_inference_checkpoint,
    load_inference_config,
)


class GaussianMemory:
    def __init__(
        self,
        checkpoint,
        config,
        *,
        device="cuda:0",
        max_gaussians=10240,
        min_gaussians=1024,
        retrieval_tokens=2048,
        vae_lifting=True,
    ):
        self.device = torch.device(device)
        self.vae_lifting = bool(vae_lifting)
        self.conf = OmegaConf.create(load_inference_config(config, "l3g-mem"))
        self.model = get_model(self.conf.model.name)(self.conf.model)
        payload = load_inference_checkpoint(checkpoint, "l3g-mem")
        weights = {
            key.removeprefix("module.").removeprefix("_orig_mod."): value
            for key, value in payload["state_dict"].items()
        }
        self.model.load_state_dict(weights, strict=True)
        self.model.vae_lifting_enabled = self.vae_lifting
        del payload, weights
        self.model.to(self.device).eval().requires_grad_(False)
        self.retrieval_tokens = int(retrieval_tokens)
        if self.retrieval_tokens <= 0:
            raise ValueError("retrieval_tokens must be positive")
        for conf in (self.conf.model, self.model.conf):
            with read_write(conf):
                conf.refinement.max_parents = self.retrieval_tokens
        self.set_budget(min_gaussians, max_gaussians)
        self.state = None
        self.step = 0
        self.last_frame = -1
        self.bounds_scale = 1.0

    def set_budget(self, minimum, maximum):
        group = int(self.conf.model.gaussians_per_prototype)
        if minimum <= 0 or maximum < minimum or minimum % group or maximum % group:
            raise ValueError(
                f"Gaussian budgets must be positive multiples of {group}, min <= max"
            )
        for conf in (self.conf.model, self.model.conf):
            with read_write(conf):
                conf.adaptive_spawn.min_gaussians = int(minimum)
                conf.adaptive_spawn.max_gaussians = int(maximum)
        self.model.eval_query_count_override = maximum // group
        self.model.query_count_override = maximum // group
        self.minimum, self.maximum = minimum, maximum

    def views(self, poses, intrinsics, frame_ids, rgb=None):
        count = len(poses)
        height, width = (
            int(self.conf.data.output_height),
            int(self.conf.data.output_width),
        )
        transform = torch.tensor(
            [[width / 832, 0, 0], [0, height / 480, 0], [0, 0, 1.0]]
        )
        k = transform.double() @ torch.as_tensor(intrinsics, dtype=torch.float64).cpu()
        camera = torch.stack(
            [
                torch.full((count,), width),
                torch.full((count,), height),
                k[:, 0, 0],
                k[:, 1, 1],
                k[:, 0, 2],
                k[:, 1, 2],
            ],
            dim=-1,
        ).float()
        images = torch.zeros(count, 3, height, width)
        if rgb is not None:
            if rgb.shape[:2] != (3, count):
                raise ValueError("RGB views must be [3,views,H,W]")
            images = F.interpolate(
                rgb.permute(1, 0, 2, 3).float().cpu(), size=(height, width), mode="area"
            )
            images = images.add(1).mul(0.5).clamp(0, 1)
        ids = torch.as_tensor(frame_ids, dtype=torch.long)
        return {
            "image": images,
            "camera": Camera(camera),
            "pose": Pose.from_4x4mat(torch.as_tensor(poses, dtype=torch.float32).cpu()),
            "index": ids,
            "frame_index": ids,
            "near": torch.full(
                (count,), float(self.conf.data.near) / self.bounds_scale
            ),
            "far": torch.full((count,), float(self.conf.data.far) / self.bounds_scale),
        }

    @torch.inference_mode()
    def update(self, poses, intrinsics, frame_ids, latents, rgb):
        ids = list(map(int, frame_ids))
        if not ids:
            raise ValueError("Supply at least one RGB view per update")
        if self.vae_lifting and (
            latents is None or len(ids) != latents.shape[1] or latents.shape[0] != 16
        ):
            raise ValueError("Supply one [16,60,104] latent and RGB view per camera")
        if any(a >= b for a, b in zip(ids, ids[1:])):
            raise ValueError("Observation IDs must increase strictly")
        if ids[0] <= self.last_frame:
            raise ValueError("Observations must be newer than the existing memory")
        views = self.views(poses, intrinsics, ids, rgb)
        if self.vae_lifting:
            views["vae_feature"] = latents.detach().float().cpu().permute(1, 0, 2, 3)
        target = mappings.map_tensor(views, lambda value: value[-1:])
        target["image"] = torch.zeros_like(target["image"])
        if self.vae_lifting:
            target["vae_feature"] = torch.zeros_like(target["vae_feature"])
        data = {
            "chunk_index": self.step,
            "reference_context_index": 0,
            "context_view_count": len(ids),
            "target_view_count": 1,
            "context_frame_indices": views["frame_index"].clone(),
            "target_frame_indices": target["frame_index"].clone(),
            "target_is_extrapolation": torch.ones(1, dtype=torch.bool),
            "context": views,
            "target": target,
        }
        batch = mappings.batch_to_device(
            workers.collate([data]), self.device, non_blocking=False
        )
        with (
            torch.cuda.device(self.device),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            _, state = self.model.forward_step(
                batch,
                self.state,
                chunk_index=self.step,
                render_data=batch,
                detach_cache=True,
                sdpa_backend="flash",
            )
        if not torch.isfinite(state.raw_gaussians.data_).all() or (
            state.vae_features is not None
            and not torch.isfinite(state.vae_features).all()
        ):
            raise RuntimeError("Non-finite Gaussian memory update")
        self.state = state
        self.last_frame = ids[-1]
        self.step += 1
        return int(state.raw_gaussians.num_gaussians)

    @torch.inference_mode()
    def render(self, poses, intrinsics, *, rgb=False):
        if self.state is None:
            raise RuntimeError("Initialize memory before rendering")
        views = self.views(poses, intrinsics, range(len(poses)))
        if self.vae_lifting:
            views["vae_feature"] = torch.zeros(len(poses), 16, 60, 104)
        batch = mappings.batch_to_device(
            workers.collate([{"target": views}]), self.device
        )
        geometry = Gaussians(self.state.raw_gaussians.data_.float())
        features = opacity = None
        with torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            if self.vae_lifting:
                out = self.model._render_vae_state(
                    geometry, self.state.vae_features.float(), batch
                )
                features = out["target_vae_feature"][0].permute(1, 0, 2, 3).float()
                opacity = out["target_vae_alpha"][0].permute(1, 0, 2, 3).float()
            images = None
            if rgb:
                images = (
                    Gaussians(geometry.data_[0])
                    .render_view(
                        views["camera"].to(self.device),
                        views["pose"].to(self.device),
                        rendering_mode="RGB",
                    )["rendering"]
                    .clamp(0, 1)
                    .cpu()
                )
        if self.vae_lifting and (
            not torch.isfinite(features).all() or not torch.isfinite(opacity).all()
        ):
            raise RuntimeError("Non-finite memory rendering")
        return {
            "gs_features": features,
            "gs_opacity": opacity,
            "gs_mask": opacity >= 0.5 if opacity is not None else None,
            "rgb": images,
        }

    @torch.inference_mode()
    def _depth_buffers(self, pose, intrinsics):
        views = self.views(np.asarray(pose)[None], np.asarray(intrinsics)[None], [0])
        out = Gaussians(self.state.raw_gaussians.data_[0].float()).render_view(
            views["camera"].to(self.device),
            views["pose"].to(self.device),
            rendering_mode="ED",
        )
        return out

    @torch.inference_mode()
    def render_depth(self, pose, intrinsics):
        out = self._depth_buffers(pose, intrinsics)
        return out["rendering"].detach().float().cpu().numpy(), out[
            "alphas"
        ].detach().float().cpu().numpy()

    @torch.inference_mode()
    def seed_median_depth(self, pose, intrinsics):
        out = self._depth_buffers(pose, intrinsics)
        depth = out["rendering"]
        valid = (out["alphas"] > 0.5) & torch.isfinite(depth) & (depth > 0)
        if not valid.any():
            raise ValueError("Monocular memory has no valid seed depth")
        return float(depth[valid].median())

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = self.state
        data = {"gaussians": state.raw_gaussians.data_.detach().float().cpu().numpy()}
        if state.vae_features is not None:
            data["vae_features"] = state.vae_features.detach().float().cpu().numpy()
        np.savez_compressed(path, **data)
