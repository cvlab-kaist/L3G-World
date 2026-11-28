"""Preserve Cosmos spatial RoPE and replace only temporal positions for references."""

import torch


def generate_embeddings(self, shape, fps=None):
    _, t, h, w, _ = shape
    if h > self.max_h or w > self.max_w:
        raise ValueError("Spatial RoPE size exceeded")
    ids = self.temporal_ids.to(self.seq.device)
    if len(ids) != t or self.enable_fps_modulation:
        raise ValueError("Expected explicit temporal IDs and disabled FPS modulation")
    hf = 1.0 / ((10000.0 * self.h_ntk_factor) ** self.dim_spatial_range.float())
    wf = 1.0 / ((10000.0 * self.w_ntk_factor) ** self.dim_spatial_range.float())
    tf = 1.0 / ((10000.0 * self.t_ntk_factor) ** self.dim_temporal_range.float())
    et = torch.outer(ids.float(), tf)[:, None, None].expand(t, h, w, -1)
    eh = torch.outer(self.seq[:h], hf)[None, :, None].expand(t, h, w, -1)
    ew = torch.outer(self.seq[:w], wf)[None, None, :].expand(t, h, w, -1)
    return torch.cat([et, eh, ew] * 2, dim=-1).reshape(t * h * w, 1, 1, -1).float()
