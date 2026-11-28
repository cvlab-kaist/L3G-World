"""Official release asset names and teacher construction."""

from pathlib import Path

import torch
import yaml

from l3g_world.src.util import CONFIG_DIR

REPOSITORY = "wlsgur1018/L3G-World"
BASE_REPOSITORY = "nvidia/Cosmos-Predict2.5-2B"
BASE_REVISION = "85f8ae7bfe8f5525c8d103429524dcf12f98bf7b"
BASE_FILE = "base/pre-trained/d20b7120-df3e-4911-919d-db6e08bad31c_ema_bf16.pt"
WAN_REPOSITORY = "Wan-AI/Wan2.1-T2V-1.3B"
WAN_REVISION = "37ec512624d61f7aa208f7ea8140a131f93afc9a"
INFERENCE_FORMAT = "l3g-world-inference"
FORMAT_VERSION = 1


def _validate_format(payload, model_type, path):
    if (
        not isinstance(payload, dict)
        or payload.get("format") != INFERENCE_FORMAT
        or payload.get("format_version") != FORMAT_VERSION
        or payload.get("model_type") != model_type
    ):
        raise ValueError(f"Expected a released {model_type} inference file at {path}")


def load_inference_config(path, model_type):
    with Path(path).open() as source:
        config = yaml.safe_load(source)
    _validate_format(config, model_type, path)
    if not isinstance(config.get("model"), dict):
        raise ValueError(f"Missing model configuration in {path}")
    if model_type == "l3g-mem" and not isinstance(
        config["model"].get("global_attention"), dict
    ):
        raise ValueError(f"Missing L3G-Mem global_attention configuration in {path}")
    return config


def load_inference_checkpoint(path, model_type):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    _validate_format(checkpoint, model_type, path)
    weights = checkpoint.get("state_dict")
    if (
        not isinstance(weights, dict)
        or not weights
        or any(not torch.is_tensor(v) for v in weights.values())
    ):
        raise ValueError(f"Missing model tensors in {path}")
    return checkpoint


def require_assets(root, *, generation=False, vae=True, config_dir=CONFIG_DIR):
    root = Path(root).resolve()
    config_dir = Path(config_dir).resolve()
    names = ["L3G-Mem.pt"]
    configs = ["L3G-Mem.yaml"]
    if vae or generation:
        names += ["Wan2.1_VAE.pth"]
    if generation:
        names += ["L3G-Gen.pt", Path(BASE_FILE).name]
        configs += ["L3G-Gen.yaml"]
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing model assets under " + str(root) + ": " + ", ".join(missing)
        )
    missing = [name for name in configs if not (config_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing model configs under " + str(config_dir) + ": " + ", ".join(missing)
        )
    return root


def load_teacher(root, conditioning, device, *, config_dir=CONFIG_DIR):
    from l3g_world.src.l3g_gen.model import CosmosI2VUCPELoRA

    root = Path(root)
    config = load_inference_config(Path(config_dir) / "L3G-Gen.yaml", "l3g-gen")
    checkpoint = load_inference_checkpoint(root / "L3G-Gen.pt", "l3g-gen")
    if (
        checkpoint.get("base_model") != BASE_REPOSITORY
        or checkpoint.get("base_checkpoint") != Path(BASE_FILE).name
        or checkpoint.get("projection_sha256") != conditioning.projection_sha256
    ):
        raise ValueError(
            "The L3G-Gen checkpoint requires its original Cosmos base and text projection"
        )
    kwargs = dict(config["model"])
    kwargs.update(
        pretrained_checkpoint=str(root / Path(BASE_FILE).name),
        null_context=conditioning.null_context,
        projection_sha256=conditioning.projection_sha256,
    )
    if kwargs.get("reference_rope_offset", -128) != -128:
        raise ValueError("The released teacher expects reference RoPE offset -128")
    model = CosmosI2VUCPELoRA(**kwargs)
    state = dict(
        parameters=checkpoint["state_dict"],
        pretrained_checkpoint=checkpoint["base_checkpoint"],
        projection_sha256=checkpoint["projection_sha256"],
    )
    model.load_checkpoint_state_dict(state, allow_pretrained_relocation=True)
    del checkpoint, state
    return model.to(device).eval().requires_grad_(False)
