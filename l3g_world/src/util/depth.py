"""First-image depth references and one fixed camera-to-memory scale."""

import gc
from pathlib import Path
import numpy as np
from PIL import Image

from l3g_world.src.util.geometry import SIZE

DA3_MODEL_NAME = "DA3NESTED-GIANT-LARGE-1.1"
DA3_MODEL = Path("checkpoints") / DA3_MODEL_NAME


def resize_depth(values, size, *, box=None):
    return np.asarray(
        Image.fromarray(np.asarray(values, dtype=np.float32)).resize(
            size, Image.Resampling.NEAREST, box=box
        )
    ).copy()


def load_depth(path, image_size):
    with np.load(path, allow_pickle=False) as data:
        depth = np.asarray(data["depth"], dtype=np.float32)
        mask = (
            np.asarray(data["valid_mask"], dtype=bool)
            if "valid_mask" in data
            else np.ones_like(depth, dtype=bool)
        )
        meters = (
            float(data["meters_per_unit"].item()) if "meters_per_unit" in data else None
        )
    if (
        depth.ndim != 2
        or depth.shape != (image_size[1], image_size[0])
        or mask.shape != depth.shape
    ):
        raise ValueError(
            "depth and valid_mask must match the input image's original [height,width]"
        )
    if meters is not None and (not np.isfinite(meters) or meters <= 0):
        raise ValueError("meters_per_unit must be finite and positive")
    mask &= np.isfinite(depth) & (depth > 0)
    depth = np.where(mask, depth, 0)
    width, height = image_size
    scale = max(SIZE[0] / width, SIZE[1] / height)
    cw, ch = SIZE[0] / scale, SIZE[1] / scale
    left, top = (width - cw) / 2, (height - ch) / 2
    box = (left, top, left + cw, top + ch)
    return (
        resize_depth(depth, SIZE, box=box),
        resize_depth(mask, SIZE, box=box) > 0.5,
        meters,
    )


def estimate_metric_depth(image, intrinsics, model_path=DA3_MODEL, device="cuda:0"):
    if isinstance(model_path, Path) and not model_path.is_dir():
        raise FileNotFoundError(
            f"Missing DA3 checkpoint directory: {model_path}. "
            "Download the optional depth checkpoint as described in README.md."
        )
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as error:
        raise ImportError(
            "Install the optional Depth Anything 3 dependencies described in README.md, "
            "or provide --depth instead"
        ) from error
    import torch

    model = DepthAnything3.from_pretrained(str(model_path)).to(device).eval()
    try:
        with torch.inference_mode():
            prediction = model.inference(
                image=[image],
                process_res=504,
                process_res_method="upper_bound_resize",
                infer_gs=False,
            )
        if not prediction.is_metric:
            raise ValueError("Use DA3NESTED-GIANT-LARGE-1.1 for metric depth")
        depth = np.asarray(prediction.depth[0], dtype=np.float32)
        h, w = depth.shape
        known_focal = (
            intrinsics[0, 0] * w / image.width + intrinsics[1, 1] * h / image.height
        ) / 2
        predicted_focal = float(
            (prediction.intrinsics[0, 0, 0] + prediction.intrinsics[0, 1, 1]) / 2
        )
        if not np.isfinite(predicted_focal) or predicted_focal <= 0:
            raise ValueError("DA3 returned invalid intrinsics")
        depth = depth * (known_focal / predicted_focal)
        mask = np.isfinite(depth) & (depth > 0)
        if prediction.sky is not None:
            mask &= ~np.asarray(prediction.sky[0], dtype=bool)
        if prediction.conf is not None and mask.any():
            confidence = np.asarray(prediction.conf[0])
            mask &= np.isfinite(confidence) & (
                confidence >= np.median(confidence[mask])
            )
        return resize_depth(depth, SIZE), resize_depth(mask, SIZE) > 0.5
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def camera_to_native_scale(native_depth, opacity, reference_depth, valid_mask):
    native = np.asarray(native_depth, dtype=np.float64).squeeze()
    alpha = np.asarray(opacity).squeeze()
    if native.ndim != 2 or alpha.shape != native.shape:
        raise ValueError("Expected a rendered depth and opacity map")
    reference = resize_depth(reference_depth, (native.shape[1], native.shape[0]))
    valid = resize_depth(valid_mask, (native.shape[1], native.shape[0])) > 0.5
    valid &= (
        np.isfinite(native) & (native > 0) & np.isfinite(reference) & (reference > 0)
    )
    valid &= np.isfinite(alpha) & (alpha >= 0.5)
    if valid.sum() < 128:
        raise ValueError(
            "Not enough valid seed/reference depth overlap to estimate scale"
        )
    log_ratio = np.log(native[valid]) - np.log(reference[valid])
    center = np.median(log_ratio)
    spread = 1.4826 * np.median(np.abs(log_ratio - center))
    inliers = np.abs(log_ratio - center) <= max(0.1, 3 * spread)
    if inliers.sum() < 128:
        raise ValueError("Not enough consistent depth pixels to estimate scale")
    scale = float(np.exp(np.median(log_ratio[inliers])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Depth alignment produced an invalid scale")
    return scale
