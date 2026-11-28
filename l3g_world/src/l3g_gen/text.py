"""Prepare projected Reason1 contexts once and reuse them in every DiT call."""

from dataclasses import dataclass
import gc

import torch
from torch import nn

REASON1_REPO = "nvidia/Cosmos-Reason1-7B"
REASON1_REVISION = "3210bec0495fdc7a8d3dbb8d58da5711eab4b423"
SYSTEM_PROMPT = (
    "You are a helpful assistant who will provide prompts to an image generator."
)
# The original teacher adapter records this serialized projection artifact ID.
PROJECTION_ID = "39d0b751a0dbd8b9ca62892ce264c5b6f9a50117f75a6bb32ac767e6de56557b"


@dataclass
class TextConditioning:
    contexts: dict[str, torch.Tensor]
    null_context: torch.Tensor
    projection_sha256: str = PROJECTION_ID


def prepare_projection(net, projection_sha256):
    if projection_sha256 != PROJECTION_ID:
        raise ValueError("Unexpected text projection identity")
    net.crossattn_proj.requires_grad_(False)
    net.use_crossattn_projection = False
    return projection_sha256


def projection_from_base(base_checkpoint):
    base = torch.load(base_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    prefix = "net.crossattn_proj."
    state = {
        name.removeprefix(prefix): value
        for name, value in base.items()
        if name.startswith(prefix)
    }
    projection = nn.Sequential(nn.Linear(100352, 1024), nn.GELU()).to(
        dtype=torch.bfloat16
    )
    projection.load_state_dict(state, strict=True)
    del base, state
    return projection.eval().requires_grad_(False)


@torch.inference_mode()
def prepare_text(prompts, base_checkpoint, *, model_path=None, device="cuda:0"):
    """Return small CPU tensors. Reason1 and its projection are released here.

    Tokenization, padding, hidden-layer normalization, and projection follow the
    teacher's training convention. No prompt cache files are read or written.
    """
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    prompts = list(dict.fromkeys(prompts))
    if not prompts or any(not prompt.strip() for prompt in prompts):
        raise ValueError("Provide nonempty text prompts")
    projection = projection_from_base(base_checkpoint).to(device)
    # Training CFG uses projected raw-zero conditioning, not an encoded empty string.
    null_context = (
        torch.nn.functional.gelu(projection[0].bias)[None, None]
        .expand(1, 512, 1024)
        .clone()
        .cpu()
    )
    source = model_path or REASON1_REPO
    options = {} if model_path else {"revision": REASON1_REVISION}
    processor = AutoProcessor.from_pretrained(source, **options)
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            source, torch_dtype=torch.bfloat16, attn_implementation="sdpa", **options
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    contexts = {}
    try:
        for prompt in prompts:
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                },
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
            ]
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                add_vision_id=False,
            )
            tokens = processor(text=[text], return_tensors="pt")["input_ids"][
                0
            ].tolist()
            tokens = tokens[:512] + [processor.tokenizer.pad_token_id] * max(
                0, 512 - len(tokens)
            )
            result = model.model(
                input_ids=torch.tensor([tokens], device=device),
                attention_mask=None,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            layers = [
                (value - value.mean(dim=-1, keepdim=True))
                / (value.std(dim=-1, keepdim=True) + 1e-8)
                for value in result.hidden_states[1:]
            ]
            context = projection(torch.cat(layers, dim=-1)).cpu()
            if context.shape != (1, 512, 1024) or not torch.isfinite(context).all():
                raise RuntimeError(
                    "Reason1 returned invalid projected text conditioning"
                )
            contexts[prompt] = context
            del result, layers
    finally:
        del model, projection, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return TextConditioning(contexts, null_context)
