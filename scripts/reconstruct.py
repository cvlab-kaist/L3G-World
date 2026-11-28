"""Reconstruct posed video online with persistent RGB and latent Gaussian memory."""

import argparse
from collections import deque
from contextlib import ExitStack
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import av
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from l3g_world.src.util.checkpoints import CONFIG_DIR, require_assets
from l3g_world.src.util.geometry import crop_image, load_cameras, normalized_poses
from l3g_world.src.util.io import VideoWriter
from l3g_world.src.l3g_mem.runtime import GaussianMemory
from l3g_world.src.util.vae import VideoVAE
from l3g_world.src.util.visualization import FeaturePCA


@torch.inference_mode()
def run(args):
    assets = require_assets(
        args.checkpoints, vae=not args.no_vae, config_dir=args.config_dir
    )
    poses, intrinsics = load_cameras(args.cameras)
    total = min(len(poses), args.max_frames) if args.max_frames else len(poses)
    if total < 1 + (args.views_per_update - 1) * args.observation_stride:
        raise ValueError("Not enough frames for the initial memory update")
    scale_indices = None
    if not args.full_clip_normalization:
        scale_indices = np.arange(args.views_per_update) * args.observation_stride
    normalized, diameter = normalized_poses(poses, scale_indices=scale_indices)
    if not args.full_clip_normalization:
        multiplier = args.normalization_multiplier * args.views_per_update / 9
        normalized[:, :3, 3] *= multiplier
        diameter /= multiplier
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    memory = GaussianMemory(
        assets / "L3G-Mem.pt",
        args.config_dir / "L3G-Mem.yaml",
        device=args.device,
        min_gaussians=args.min_gaussians,
        max_gaussians=args.max_gaussians,
        retrieval_tokens=args.retrieval_tokens,
        vae_lifting=not args.no_vae,
    )
    memory.bounds_scale = diameter
    vae = VideoVAE(assets / "Wan2.1_VAE.pth", args.device) if not args.no_vae else None
    pending_ids, pending_latents, pending_rgb = [], [], []
    last_frames = deque(maxlen=4)
    stream_frames = []
    pca = None
    count = 0
    with ExitStack() as stack:
        source = stack.enter_context(av.open(str(args.video)))
        stream = source.streams.video[0]
        stream.codec_context.thread_count = 2
        fps = args.fps or float(stream.average_rate)
        names = ("input", "rgb") if args.no_vae else ("input", "rgb", "vae_pca")
        writers = {
            name: stack.enter_context(VideoWriter(args.output / f"{name}.mp4", fps))
            for name in names
        }
        for index, frame in enumerate(source.decode(stream)):
            if index >= total:
                break
            image, k = crop_image(frame.to_image(), intrinsics[index])
            rgb = (
                torch.from_numpy(np.array(image))
                .permute(2, 0, 1)
                .float()
                .div(127.5)
                .sub(1)
            )
            intrinsics[index] = k
            last_frames.append(rgb)
            latent = None
            if args.no_vae:
                observed = index % args.observation_stride == 0 or index == total - 1
            elif index == 0:
                if args.observation_stride == 1:
                    for phase in range(4):
                        value = vae.encode_stream(rgb[:, None], stream=phase)
                        if phase == 0:
                            latent = value
                else:
                    latent = vae.encode_stream(rgb[:, None])
            elif args.observation_stride == 1:
                block = [last_frames[0]] * (4 - len(last_frames)) + list(last_frames)
                latent = vae.encode_stream(torch.stack(block, dim=1), stream=index % 4)
            else:
                stream_frames.append(rgb)
                if len(stream_frames) == 4 or index == total - 1:
                    block = stream_frames + [stream_frames[-1]] * (
                        4 - len(stream_frames)
                    )
                    latent = vae.encode_stream(torch.stack(block, dim=1))
                    stream_frames.clear()
            if not args.no_vae:
                observed = latent is not None
            if observed:
                pending_ids.append(index)
                if latent is not None:
                    pending_latents.append(latent)
                pending_rgb.append(rgb)
            if pending_ids and (
                len(pending_ids) == args.views_per_update or index == total - 1
            ):
                ids = np.array(pending_ids)
                gaussian_count = memory.update(
                    normalized[ids],
                    intrinsics[ids],
                    ids,
                    torch.cat(pending_latents, dim=1) if pending_latents else None,
                    torch.stack(pending_rgb, dim=1),
                )
                memory.save(args.output / "memory" / f"{index:06d}.npz")
                print(
                    f"Update {memory.step}, input frame {index}, {gaussian_count} Gaussians",
                    flush=True,
                )
                if pca is None and not args.no_vae:
                    pca = FeaturePCA(memory.state.vae_features)
                pending_ids.clear()
                pending_latents.clear()
                pending_rgb.clear()
            if memory.state is None:
                rendered_rgb = rendered_vae = np.zeros((480, 832, 3), dtype=np.uint8)
            else:
                camera = normalized[index].copy()
                if args.observer_offset:
                    depth = memory.seed_median_depth(
                        normalized[index], intrinsics[index]
                    )
                    camera[:3, 3] += camera[:3, :3] @ np.array(
                        [0, -0.06 * depth, -args.observer_offset * depth]
                    )
                rendered = memory.render(
                    camera[None], intrinsics[index : index + 1], rgb=True
                )
                rendered_rgb = F.interpolate(
                    rendered["rgb"], (480, 832), mode="bilinear", align_corners=False
                )
                rendered_rgb = (
                    rendered_rgb[0].permute(1, 2, 0).mul(255).round().byte().numpy()
                )
                if not args.no_vae:
                    rendered_vae = pca.render(rendered["gs_features"][:, 0])
            writers["input"].append([np.array(image)])
            writers["rgb"].append([rendered_rgb])
            if not args.no_vae:
                writers["vae_pca"].append([rendered_vae])
            count += 1
        if count != total:
            raise ValueError(
                f"Video ended at frame {count}, but {total} cameras were requested"
            )
    np.savez_compressed(
        args.output / "cameras.npz", c2w=normalized[:total], K=intrinsics[:total]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-gaussians", type=int, default=10240)
    parser.add_argument(
        "--min-gaussians",
        type=int,
        default=2048,
        help="Minimum new Gaussians per memory update",
    )
    parser.add_argument("--retrieval-tokens", type=int, default=1024)
    parser.add_argument("--views-per-update", type=int, default=9)
    parser.add_argument("--observation-stride", type=int, choices=[1, 4], default=4)
    parser.add_argument("--full-clip-normalization", action="store_true")
    parser.add_argument("--normalization-multiplier", type=float, default=0.2)
    parser.add_argument(
        "--no-vae",
        action="store_true",
        help="Skip video VAE encoding and latent lifting",
    )
    parser.add_argument("--observer-offset", type=float, default=0.0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.views_per_update < 2 or (
        args.max_frames is not None and args.max_frames < 1
    ):
        parser.error("Use at least two views per update and a positive frame limit")
    if not 0 < args.min_gaussians <= args.max_gaussians:
        parser.error(
            "--min-gaussians must be positive and must not exceed --max-gaussians"
        )
    if not args.full_clip_normalization and (
        not np.isfinite(args.normalization_multiplier)
        or args.normalization_multiplier <= 0
    ):
        parser.error("--normalization-multiplier must be finite and positive")
    run(args)


if __name__ == "__main__":
    main()
