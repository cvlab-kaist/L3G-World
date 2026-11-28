"""Generate a camera-controlled world from one image and a text prompt."""

import argparse
import json
import random
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
import torch

from l3g_world.src.util.checkpoints import (
    BASE_FILE,
    CONFIG_DIR,
    load_teacher,
    require_assets,
)
from l3g_world.src.util.geometry import (
    crop_image,
    load_camera_calibration,
    load_cameras,
)
from l3g_world.src.util.depth import (
    DA3_MODEL_NAME,
    load_depth,
    estimate_metric_depth,
    camera_to_native_scale,
)
from l3g_world.src.l3g_gen.history import generation_batch, record_history
from l3g_world.src.util.io import VideoWriter, move_tensors, rgb_uint8
from l3g_world.src.l3g_mem.seed import initialize_seed
from l3g_world.src.l3g_gen.text import prepare_text


@torch.inference_mode()
def run(args):
    assets = require_assets(
        args.checkpoints, generation=True, config_dir=args.config_dir
    )
    poses, intrinsics = load_cameras(args.cameras)
    depth_path = args.depth
    calibration = (
        load_camera_calibration(
            args.image, args.cameras, seed_gaussians=args.seed_gaussians, seed=args.seed
        )
        if depth_path is None
        else None
    )
    metadata = (
        json.loads((args.cameras.resolve().parent / "source.json").read_text())
        if calibration is not None
        else {}
    )
    if args.seed is None:
        args.seed = int((calibration or {}).get("seed", metadata.get("seed", 0)))
    if args.fps is None:
        args.fps = float(metadata.get("fps", 24.0))
    if not np.isfinite(args.fps) or args.fps <= 0:
        raise ValueError("FPS must be positive")
    if len(poses) < 2:
        raise ValueError("A generation path needs at least two cameras")
    if args.chunks:
        poses = poses[: 1 + 80 * args.chunks]
        intrinsics = intrinsics[: len(poses)]
    poses = np.linalg.inv(poses[0]) @ poses
    original_image = Image.open(args.image).convert("RGB")
    image, intrinsics = crop_image(original_image, intrinsics)
    prompt = args.text_prompt.read_text().strip() if args.text_prompt else args.prompt
    if not prompt:
        raise ValueError("Provide --prompt or --text-prompt")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    reference_depth = valid_depth = meters_per_unit = None
    if depth_path is not None:
        reference_depth, valid_depth, meters_per_unit = load_depth(
            depth_path, original_image.size
        )
    elif calibration is None:
        print("Estimating first-frame metric depth", flush=True)
        reference_depth, valid_depth = estimate_metric_depth(
            image, intrinsics[0], args.da3_model, args.device
        )
        meters_per_unit = 1.0
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print("Preparing text conditioning", flush=True)
    text = prepare_text(
        [prompt],
        assets / Path(BASE_FILE).name,
        model_path=args.reason1,
        device=args.device,
    )
    context = text.contexts[prompt].to(args.device)
    unseeded_calibration = calibration is not None and "seed" not in calibration
    generator = (
        load_teacher(assets, text, args.device, config_dir=args.config_dir)
        if unseeded_calibration
        else None
    )
    print("Initializing Gaussian memory", flush=True)
    memory, vae, input_latent = initialize_seed(
        image,
        intrinsics[0],
        assets,
        device=args.device,
        seed=args.seed,
        min_gaussians=args.min_gaussians,
        seed_gaussians=args.seed_gaussians,
        retrieval_tokens=args.retrieval_tokens,
        reset_rng=not unseeded_calibration,
        config_dir=args.config_dir,
    )
    if reference_depth is not None:
        native_depth, opacity = memory.render_depth(poses[0], intrinsics[0])
        scale_mode = "provided-depth" if depth_path is not None else "metric-depth"
        scale = camera_to_native_scale(
            native_depth, opacity, reference_depth, valid_depth
        )
    elif calibration is not None:
        scale_mode = "calibrated"
        scale = float(calibration["camera_to_native_scale"])
    metric_poses = poses.copy() if meters_per_unit is not None else None
    if metric_poses is not None:
        metric_poses[:, :3, 3] *= meters_per_unit * args.translation_scale
    reviewed_poses = poses.copy() if calibration is not None else None
    if reviewed_poses is not None:
        reviewed_poses[:, :3, 3] *= args.translation_scale
    poses[:, :3, 3] *= scale * args.translation_scale
    print(
        f"Camera scale: {scale_mode}, camera-to-native factor {scale:.9g}", flush=True
    )
    # Seed geometry, learned tokens and recurrent K/V remain in their native gauge.
    camera_arrays = dict(c2w=poses, K=intrinsics)
    if metric_poses is not None:
        camera_arrays["c2w_metric"] = metric_poses
    np.savez_compressed(args.output / "cameras.npz", **camera_arrays)
    frame_count = len(poses)
    chunks = (frame_count - 2) // 80 + 1
    padded_indices = np.minimum(np.arange(1 + 80 * chunks), frame_count - 1)
    poses, intrinsics = poses[padded_indices], intrinsics[padded_indices]
    conditioning_poses = (
        metric_poses[padded_indices]
        if metric_poses is not None
        else reviewed_poses[padded_indices]
        if reviewed_poses is not None
        else poses
    )
    if reviewed_poses is not None:
        print("UCPE camera units: reviewed depth-normalized coordinates", flush=True)
    image.save(args.output / "input.png")
    (args.output / "prompt.txt").write_text(prompt + "\n")
    memory.save(args.output / "memory/000000.npz")
    memory.set_budget(args.min_gaussians, args.max_gaussians)
    if generator is None:
        print("Loading teacher", flush=True)
        generator = load_teacher(assets, text, args.device, config_dir=args.config_dir)
    anchor, history = input_latent, {}
    memory_rgb_frames = (
        list(range(4, 81, 4))
        if args.views_per_update == 20
        else [4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80]
    )
    frames_folder = args.output / "frames" if args.save_frames else None
    with (
        VideoWriter(
            args.output / "generated.mp4", args.fps, png_folder=frames_folder
        ) as video,
        VideoWriter(args.output / "memory_condition.mp4", args.fps) as condition_video,
    ):
        for chunk in range(chunks):
            frame_ids = np.arange(chunk * 80, chunk * 80 + 81, 4)
            valid_frames = min(81, frame_count - chunk * 80)
            rendered = memory.render(poses[frame_ids], intrinsics[frame_ids], rgb=True)
            if valid_frames < 81:
                last_render = (valid_frames - 1 + 3) // 4
                for name, values in rendered.items():
                    axis = 0 if name == "rgb" else 1
                    if values is not None and last_render < 20:
                        indices = torch.arange(21, device=values.device).clamp_max(
                            last_render
                        )
                        rendered[name] = values.index_select(axis, indices)
            batch, audit = generation_batch(
                conditioning_poses,
                intrinsics,
                chunk,
                anchor,
                context,
                rendered,
                history,
                rotation_weight=args.rotation_weight,
                input_sink=input_latent if args.input_sink else None,
            )
            batch = move_tensors(batch, args.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                generated = generator.sample(
                    batch, steps=args.steps, guidance=args.guidance
                )[0]
            positions = generator.net.pos_embedder.temporal_ids.detach().cpu().tolist()
            if positions != audit["reference_rope_positions"] + list(range(21)):
                raise RuntimeError(
                    "Actual reference RoPE positions differ from the trained convention"
                )
            if not torch.isfinite(generated).all() or not torch.equal(
                generated[:, :1].cpu(), anchor
            ):
                raise RuntimeError(
                    "Generation changed the boundary latent or produced non-finite values"
                )
            rgb = vae.decode(generated)
            if generated.shape[1] != 21 or rgb.shape[1] != 81:
                raise RuntimeError("Expected 21 VAE latents and 81 decoded RGB frames")
            frames = rgb_uint8(rgb)
            video.append(frames[(0 if chunk == 0 else 1) : valid_frames])
            condition = torch.nn.functional.interpolate(
                rendered["rgb"], (480, 832), mode="bilinear", align_corners=False
            )
            condition = condition.permute(0, 2, 3, 1).mul(255).round().byte().numpy()
            dense_condition = condition[np.minimum(np.arange(81) // 4, 20)]
            if valid_frames < 81:
                dense_condition[valid_frames - 1 :] = condition[last_render]
            condition_video.append(
                dense_condition[(0 if chunk == 0 else 1) : valid_frames]
            )
            record_history(
                history, conditioning_poses, intrinsics, chunk, generated.cpu()
            )
            update_rgb_frames = np.unique(
                np.minimum(memory_rgb_frames, valid_frames - 1)
            )
            update_latents = generated[:, (update_rgb_frames + 3) // 4].cpu()
            if update_rgb_frames[-1] % 4:
                endpoint = int(update_rgb_frames[-1])
                update_latents[:, -1:] = vae.encode_image(
                    rgb[:, endpoint : endpoint + 1]
                )
            update_frame_ids = chunk * 80 + update_rgb_frames
            gaussian_count = memory.update(
                poses[update_frame_ids],
                intrinsics[update_frame_ids],
                update_frame_ids,
                update_latents,
                rgb[:, update_rgb_frames],
            )
            memory.save(
                args.output
                / "memory"
                / f"{min((chunk + 1) * 80, frame_count - 1):06d}.npz"
            )
            anchor = vae.encode_image(rgb[:, valid_frames - 1 : valid_frames])
            print(f"Chunk {chunk + 1}/{chunks}, {gaussian_count} Gaussians", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--cameras", type=Path, required=True)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument(
        "--text-prompt",
        type=Path,
        help="Path to a text file containing the video prompt",
    )
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reason1", type=Path, help="Optional local Reason1 model directory"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--fps", type=float)
    parser.add_argument(
        "--chunks", type=int, help="Limit the rollout to this many chunks"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seed-gaussians", type=int, default=10240)
    parser.add_argument("--max-gaussians", type=int, default=51200)
    parser.add_argument(
        "--min-gaussians",
        type=int,
        default=5120,
        help="Minimum new Gaussians per memory update",
    )
    parser.add_argument("--retrieval-tokens", type=int, default=2048)
    parser.add_argument("--rotation-weight", type=float, default=4.0)
    parser.add_argument(
        "--input-sink",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retain the independently encoded input image at RoPE -126",
    )
    parser.add_argument("--views-per-update", type=int, choices=(11, 20), default=20)
    parser.add_argument(
        "--depth",
        type=Path,
        help="Aligned first-frame depth NPZ; otherwise custom inputs use DA3 metric depth",
    )
    parser.add_argument(
        "--da3-model",
        help="DA3 model ID or directory; defaults to <checkpoints>/DA3NESTED-GIANT-LARGE-1.1",
    )
    parser.add_argument("--translation-scale", type=float, default=1.0)
    parser.add_argument("--save-frames", action="store_true")
    args = parser.parse_args()
    if args.da3_model is None:
        args.da3_model = args.checkpoints / DA3_MODEL_NAME
    if (
        args.steps < 1
        or (args.fps is not None and (not np.isfinite(args.fps) or args.fps <= 0))
        or not np.isfinite(args.translation_scale)
        or args.translation_scale <= 0
        or (args.chunks is not None and args.chunks < 1)
    ):
        parser.error("Steps, FPS, chunk count and translation scale must be positive")
    if not 0 < args.min_gaussians <= min(args.max_gaussians, args.seed_gaussians):
        parser.error(
            "--min-gaussians must be positive and must not exceed --max-gaussians or --seed-gaussians"
        )
    run(args)


if __name__ == "__main__":
    main()
