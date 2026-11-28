"""OpenCV camera validation, isotropic cropping, and one fixed scene gauge."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = (832, 480)


def load_camera_calibration(image_path, camera_path, *, seed_gaussians, seed=None):
    """Read a prepared scene's reviewed camera-to-native-memory conversion."""
    image_path, camera_path = Path(image_path).resolve(), Path(camera_path).resolve()
    metadata_path = camera_path.parent / "source.json"
    if image_path.parent != camera_path.parent or not metadata_path.is_file():
        return None
    calibration = json.loads(metadata_path.read_text()).get("calibration")
    if calibration is None:
        return None
    scale = float(calibration["camera_to_native_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Example camera calibration must be finite and positive")
    if int(calibration["seed_gaussians"]) != seed_gaussians:
        raise ValueError(
            "Saved calibration requires its original seed Gaussian budget; "
            "export a new viewer calibration or provide --depth"
        )
    if seed is not None and "seed" in calibration and int(calibration["seed"]) != seed:
        raise ValueError("Use the same --seed as the viewer's initial reconstruction")
    for path, key in ((image_path, "image_sha256"), (camera_path, "cameras_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != calibration[key]:
            raise ValueError(
                "Input image or cameras changed; export a new calibration or provide --depth"
            )
    return calibration


def load_cameras(path, *, expected_frames=None):
    with np.load(path, allow_pickle=False) as archive:
        poses = np.asarray(archive["c2w"], dtype=np.float64)
        intrinsics = np.asarray(archive["K"], dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses):
        raise ValueError("c2w must have shape [frames,4,4]")
    if intrinsics.shape == (3, 3):
        intrinsics = np.repeat(intrinsics[None], len(poses), axis=0)
    if intrinsics.shape != (len(poses), 3, 3):
        raise ValueError("K must have shape [3,3] or [frames,3,3]")
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError("Camera matrices must be finite")
    rotations = poses[:, :3, :3]
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous camera row")
    if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=2e-3):
        raise ValueError("Camera rotations must be orthogonal")
    if np.any(np.linalg.det(rotations) < 0.99):
        raise ValueError("Camera rotations must be right handed")
    if np.any(intrinsics[:, [0, 1], [0, 1]] <= 0):
        raise ValueError("Focal lengths must be positive")
    if expected_frames is not None and len(poses) != expected_frames:
        raise ValueError("Supply exactly one camera per input RGB frame")
    return poses, intrinsics


def crop_transform(image_size):
    width, height = image_size
    scale = max(SIZE[0] / width, SIZE[1] / height)
    crop_width, crop_height = SIZE[0] / scale, SIZE[1] / scale
    left, top = (width - crop_width) / 2, (height - crop_height) / 2
    box = (left, top, left + crop_width, top + crop_height)
    transform = np.array(
        [[scale, 0, -left * scale], [0, scale, -top * scale], [0, 0, 1.0]]
    )
    return transform, box


def crop_image(image, intrinsics):
    image = image.convert("RGB")
    transform, box = crop_transform(image.size)
    return image.resize(SIZE, Image.Resampling.BICUBIC, box=box), transform @ intrinsics


def normalized_poses(poses, *, scale_indices=None):
    relative = np.linalg.inv(poses[0]) @ poses
    centers = relative[:, :3, 3]
    if scale_indices is not None:
        centers = centers[scale_indices]
    diameter = max(
        float(np.linalg.norm(centers - center, axis=-1).max()) for center in centers
    )
    if diameter <= 1e-7:
        raise ValueError(
            "Online reconstruction needs a nonzero camera translation baseline"
        )
    relative[:, :3, 3] /= diameter
    return relative, diameter
