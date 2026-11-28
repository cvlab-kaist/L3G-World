# Modified by the L3G-World authors for inference.
# Copyright (c) Meta Platforms, Inc. and affiliates.
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,
        separate_qkv_proj: bool = False,
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.fused_attn = fused_attn
        self.separate_qkv_proj = bool(separate_qkv_proj)
        if self.separate_qkv_proj:
            self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
            self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
            self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        else:
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def forward(self, x: Tensor, pos=None, attn_mask=None) -> Tensor:
        (B, N, C) = x.shape
        if self.separate_qkv_proj:
            (q, k, v) = (
                projection(x)
                .reshape(B, N, self.num_heads, self.head_dim)
                .transpose(1, 2)
                for projection in (self.q_proj, self.k_proj, self.v_proj)
            )
        else:
            qkv = (
                self.qkv(x)
                .reshape(B, N, 3, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            (q, k, v) = qkv.unbind(0)
        (q, k) = (self.q_norm(q), self.k_norm(k))
        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)
        if attn_mask is not None:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask[None, None]
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask[:, None]
            elif attn_mask.ndim != 4:
                raise ValueError("attn_mask must have 2, 3, or 4 dimensions")
        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn = attn.masked_fill(~attn_mask, float("-inf"))
                else:
                    attn = attn + attn_mask
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,
        attn_mode: str = "softmax",
        separate_kv_proj: bool = False,
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.fused_attn = fused_attn
        self.attn_mode = attn_mode
        self.separate_kv_proj = separate_kv_proj
        valid_modes = {"softmax", "sigmoid", "linear", "slot"}
        assert attn_mode in valid_modes, f"Invalid attention mode {attn_mode}"
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        if separate_kv_proj:
            self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
            self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        else:
            self.kv_proj = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def forward(
        self,
        queries: Tensor,
        context: Tensor,
        qpos=None,
        kpos=None,
        return_attention: bool = False,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        (B, N_q, C) = queries.shape
        N_c = context.shape[1]
        q = (
            self.q_proj(queries)
            .reshape(B, N_q, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        if self.separate_kv_proj:
            k = (
                self.k_proj(context)
                .reshape(B, N_c, self.num_heads, self.head_dim)
                .permute(0, 2, 1, 3)
            )
            v = (
                self.v_proj(context)
                .reshape(B, N_c, self.num_heads, self.head_dim)
                .permute(0, 2, 1, 3)
            )
        else:
            kv = (
                self.kv_proj(context)
                .reshape(B, N_c, 2, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            (k, v) = kv.unbind(0)
        (q, k) = (self.q_norm(q), self.k_norm(k))
        if self.rope is not None:
            q = self.rope(q, qpos)
            k = self.rope(k, kpos)
        if attn_mask is not None:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask[None, None]
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask[:, None]
            elif attn_mask.ndim != 4:
                raise ValueError("attn_mask must have 2, 3, or 4 dimensions")
        use_fused = (
            self.fused_attn and self.attn_mode == "softmax" and (not return_attention)
        )
        if use_fused:
            x = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0
            )
            attn_normalized = None
        else:
            q_scaled = q * self.scale
            attn = q_scaled @ k.transpose(-2, -1)
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn = attn.masked_fill(~attn_mask, float("-inf"))
                else:
                    attn = attn + attn_mask
            if self.attn_mode == "slot":
                attn_weights = attn.softmax(dim=-2)
                attn_normalized = attn_weights / (
                    attn_weights.sum(dim=-1, keepdim=True) + 1e-08
                )
            elif self.attn_mode == "sigmoid":
                attn_weights = torch.sigmoid(attn)
                attn_normalized = attn_weights / (
                    attn_weights.sum(dim=-1, keepdim=True) + 1e-08
                )
            elif self.attn_mode == "linear":
                attn_weights = F.relu(attn)
                attn_normalized = attn_weights / (
                    attn_weights.sum(dim=-1, keepdim=True) + 1e-08
                )
            else:
                attn_normalized = attn.softmax(dim=-1)
            attn_normalized = self.attn_drop(attn_normalized)
            x = attn_normalized @ v
        x = x.transpose(1, 2).reshape(B, N_q, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        if return_attention:
            return (x, attn_normalized.mean(dim=1))
        return x
