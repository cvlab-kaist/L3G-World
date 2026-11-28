"""Past-latent retrieval using the trained reference temporal positions."""

import numpy as np
import torch

REFERENCE_OFFSET = -128
SINK_REFERENCE_OFFSET = -129
INPUT_SINK_POSITION = -126
TARGET_LATENT_INDICES = (6, 13, 20)


def nearest_history(history_poses, target_pose, rotation_weight=4.0):
    centers = history_poses[:, :3, 3]
    scale = max(float(np.linalg.norm(np.ptp(centers, axis=0))), 1e-3)
    distance = np.linalg.norm(centers - target_pose[:3, 3], axis=-1) / scale
    rotations = np.einsum("nji,jk->nik", history_poses[:, :3, :3], target_pose[:3, :3])
    angle = (
        np.arccos(np.clip((np.trace(rotations, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
        / np.pi
    )
    return int(np.argmin(distance + rotation_weight * angle))


def generation_batch(
    poses,
    intrinsics,
    chunk,
    anchor,
    context,
    rendered,
    history,
    *,
    rotation_weight=4.0,
    input_sink=None,
):
    frame_ids = np.arange(chunk * 80, chunk * 80 + 81, 4)
    target_poses, target_k = poses[frame_ids], intrinsics[frame_ids]
    candidates = sorted(frame for frame in history if 0 < frame < frame_ids[0])
    per_target = []
    if candidates:
        history_poses = np.stack([history[frame]["pose"] for frame in candidates])
        per_target = [
            candidates[
                nearest_history(history_poses, target_poses[index], rotation_weight)
            ]
            for index in TARGET_LATENT_INDICES
        ]
    # Match training's chronological reference order; independent targets may share a match.
    selected = sorted(per_target)
    refs = torch.zeros(1, 16, len(selected), 60, 104, dtype=anchor.dtype)
    for slot, frame in enumerate(selected):
        refs[0, :, slot] = history[frame]["latent"]
    latent = torch.zeros(1, 16, 21, 60, 104, dtype=anchor.dtype)
    latent[0, :, :1] = anchor
    camera = {
        "c2w_opencv_metric": torch.as_tensor(target_poses)[None],
        "intrinsics_images4": torch.as_tensor(target_k)[None],
        "image_size_hw": torch.tensor([[480, 832]]),
    }
    positions = list(range(REFERENCE_OFFSET, REFERENCE_OFFSET + len(selected)))
    reference_frames = list(selected)
    reference_poses, reference_k = poses[selected], intrinsics[selected]
    if input_sink is not None:
        if input_sink.shape != (16, 1, 60, 104):
            raise ValueError(
                "The input sink must be one independently encoded image latent"
            )
        refs = torch.cat([refs, input_sink.to(anchor)[None]], dim=2)
        reference_poses = np.concatenate([reference_poses, poses[:1]])
        reference_k = np.concatenate([reference_k, intrinsics[:1]])
        reference_frames.append(-1)
        positions = list(
            range(SINK_REFERENCE_OFFSET, SINK_REFERENCE_OFFSET + len(selected))
        )
        positions.append(INPUT_SINK_POSITION)
    batch = {
        "latent": latent,
        "context": context,
        "reference_count": torch.tensor([len(reference_frames)]),
        "reference_latents": refs,
        "reference_frame_indices": torch.tensor([reference_frames], dtype=torch.long),
        "reference_c2w": torch.as_tensor(reference_poses)[None],
        "reference_intrinsics": torch.as_tensor(reference_k)[None],
        "camera": camera,
    }
    if input_sink is not None:
        batch.update(
            input_sink_count=torch.tensor([1]),
            retrieved_reference_count=torch.tensor([len(selected)]),
            reference_temporal_ids=torch.tensor([positions], dtype=torch.long),
        )
    for name in ("gs_features", "gs_mask", "gs_opacity"):
        batch[name] = rendered[name][None]
    return batch, {
        "chunk": chunk,
        "target_frames": frame_ids.tolist(),
        "reference_frames": reference_frames,
        "reference_rope_positions": positions,
        "input_sink_count": int(input_sink is not None),
        "per_target_reference_frames": per_target,
        "target_latent_indices": list(TARGET_LATENT_INDICES),
        "rotation_weight": rotation_weight,
    }


def record_history(history, poses, intrinsics, chunk, generated):
    for local, frame in enumerate(range(chunk * 80, chunk * 80 + 81, 4)):
        if frame not in history:
            history[frame] = {
                "latent": generated[:, local].detach().cpu(),
                "pose": poses[frame].copy(),
                "K": intrinsics[frame].copy(),
            }
