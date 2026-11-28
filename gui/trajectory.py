"""Dense OpenCV trajectories from editable native-coordinate keyframes."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def interpolate_keyframes(keyframes, translation_scale=1.0):
    if not 1 <= len(keyframes) <= 512:
        raise ValueError("Use between 1 and 512 keyframes")
    if not np.isfinite(translation_scale) or translation_scale <= 0:
        raise ValueError("Translation scale must be finite and positive")
    poses = np.asarray([key["c2w"] for key in keyframes], dtype=np.float64)
    if poses.shape != (len(keyframes), 4, 4) or not np.isfinite(poses).all():
        raise ValueError("Keyframes must contain finite 4x4 camera matrices")
    r = poses[:, :3, :3]
    if (
        not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-5)
        or np.any(np.linalg.det(r) < 0.999)
    ):
        raise ValueError("Keyframes must be valid OpenCV camera-to-world transforms")
    if not np.allclose(poses[0], np.eye(4), atol=1e-6):
        raise ValueError("The first keyframe must remain at the input image camera")
    frames = []
    for key in keyframes[1:]:
        value = key.get("frames", 80)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError("Interpolation frame counts must be positive integers")
        frames.append(int(value))
    if sum(frames) > 8000:
        raise ValueError("A trajectory may contain at most 8,001 frames")
    dense = [poses[0:1].copy()]
    for index, count in enumerate(frames):
        t = np.linspace(0, 1, count + 1)[1:]
        segment = np.repeat(np.eye(4)[None], count, axis=0)
        segment[:, :3, :3] = Slerp(
            [0, 1], Rotation.from_matrix(poses[index : index + 2, :3, :3])
        )(t).as_matrix()
        segment[:, :3, 3] = (1 - t[:, None]) * poses[index, :3, 3] + t[:, None] * poses[
            index + 1, :3, 3
        ]
        dense.append(segment)
    result = np.concatenate(dense)
    result[:, :3, 3] *= translation_scale
    return result
