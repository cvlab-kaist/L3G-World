"""The SDPA fallback used by UCPE, without importing the DiffSynth pipeline."""

import torch.nn.functional as F
from einops import rearrange


def flash_attention(q, k, v, num_heads, compatibility_mode=False):
    q, k, v = [rearrange(x, "b s (n d) -> b n s d", n=num_heads) for x in (q, k, v)]
    return rearrange(F.scaled_dot_product_attention(q, k, v), "b n s d -> b s (n d)")
