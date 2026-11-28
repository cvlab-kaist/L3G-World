"""Prepare a local DL3DV scene downloaded from its official dataset repository."""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l3g_world.src.util.geometry import crop_image, load_cameras
from l3g_world.src.util.io import VideoWriter


def frame_order(frame):
    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", Path(frame["file_path"]).name)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-dir",
        type=Path,
        required=True,
        help="Downloaded scene directory containing transforms.json and images",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=24.0)
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be positive")
    transforms = args.scene_dir / "transforms.json"
    if not transforms.is_file():
        matches = list(args.scene_dir.rglob("transforms.json"))
        if len(matches) != 1:
            parser.error(
                "Point --scene-dir at one downloaded scene containing transforms.json"
            )
        transforms = matches[0]
    source = json.loads(transforms.read_text())
    frames = sorted(source["frames"], key=frame_order)
    if not frames:
        raise ValueError("The source scene has no frames")
    if any((args.output / name).exists() for name in ["input.mp4", "cameras.npz"]):
        raise FileExistsError(
            "Choose an output directory without input.mp4 or cameras.npz"
        )
    image_paths = []
    for frame in frames:
        filename = Path(frame["file_path"])
        candidates = [transforms.parent / filename]
        candidates += [
            transforms.parent / folder / filename.name
            for folder in ["images_4", "images_2", "images", "images_8"]
        ]
        path = next((path for path in candidates if path.is_file()), None)
        if path is None:
            raise FileNotFoundError(
                f"Missing source frame {filename.name} beside {transforms}"
            )
        image_paths.append(path)
    poses, intrinsics = [], []
    with VideoWriter(args.output / "input.mp4", args.fps) as writer:
        for frame, path in zip(frames, image_paths):
            camera = source | frame
            with Image.open(path) as image:
                k = np.array(
                    [
                        [camera["fl_x"], 0.0, camera["cx"]],
                        [0.0, camera["fl_y"], camera["cy"]],
                        [0.0, 0.0, 1.0],
                    ]
                )
                k[0] *= image.width / camera["w"]
                k[1] *= image.height / camera["h"]
                image, k = crop_image(image, k)
                writer.append([np.asarray(image)])
            # Nerfstudio stores OpenGL c2w; L3G-World consumes OpenCV c2w.
            pose = np.asarray(frame["transform_matrix"], dtype=np.float64)
            poses.append(pose @ np.diag([1.0, -1.0, -1.0, 1.0]))
            intrinsics.append(k)
    np.savez_compressed(
        args.output / "cameras.npz", c2w=np.stack(poses), K=np.stack(intrinsics)
    )
    load_cameras(args.output / "cameras.npz", expected_frames=len(frames))
    print(f"Prepared {len(frames)} frames at 832x480 in {args.output}")


if __name__ == "__main__":
    main()
