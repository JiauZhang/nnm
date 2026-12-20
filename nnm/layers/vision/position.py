import math

import torch
from torch import nn
from torch.nn import functional as F

from nnm.layers.sinusoidal import sinusoidal_embedding


def resize_abs_pos(abs_pos, size, mode="bicubic", antialias=True):
    dtype = abs_pos.dtype
    size = (size, size) if isinstance(size, int) else tuple(size)
    hidden = abs_pos.permute(0, 3, 1, 2).to(torch.float32)
    hidden = F.interpolate(hidden, size=size, mode=mode, antialias=antialias, align_corners=False).to(dtype)
    return hidden.permute(0, 2, 3, 1)


def merge_position_ids(grid_thw, merge_size):
    positions = []
    for frames, height, width in grid_thw.tolist():
        rows = torch.arange(height, device=grid_thw.device).view(height, 1).expand(height, width)
        cols = torch.arange(width, device=grid_thw.device).view(1, width).expand(height, width)
        block = (height // merge_size, merge_size, width // merge_size, merge_size)
        rows = rows.reshape(block).transpose(1, 2).flatten()
        cols = cols.reshape(block).transpose(1, 2).flatten()
        positions.append(torch.stack([rows, cols], dim=-1).repeat(frames, 1))
    return torch.cat(positions, dim=0)


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


class DetrSinePositionEmbedding(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        if scale is not None and not normalize:
            raise ValueError("normalize should be True if scale is passed")
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2 * math.pi if scale is None else scale

    def encode_boxes(self, boxes):
        dim_t = self.temperature ** (
            2
            * torch.div(torch.arange(self.num_pos_feats, dtype=torch.int64, device=boxes.device), 2, rounding_mode="floor")
            / self.num_pos_feats
        )
        embeddings = []
        for index in range(4):
            angle = boxes[..., index, None] * self.scale / dim_t
            embeddings.append(torch.stack((angle[..., 0::2].sin(), angle[..., 1::2].cos()), dim=-1).flatten(-2))
        y, x, w, h = embeddings
        return torch.cat((y, x, w, h), dim=-1)

    def forward(self, shape, device, dtype, mask=None):
        height, width = shape[-2:]
        if mask is None:
            mask = torch.zeros((1, height, width), device=device, dtype=torch.bool)
        not_mask = (~mask).to(dtype)
        y_embed = not_mask.cumsum(1)
        x_embed = not_mask.cumsum(2)
        eps = 1e-6
        if self.normalize:
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = self.temperature ** (
            2
            * torch.div(torch.arange(self.num_pos_feats, dtype=torch.int64, device=device), 2, rounding_mode="floor")
            / self.num_pos_feats
        )
        pos_x = x_embed[..., None] / dim_t
        pos_y = y_embed[..., None] / dim_t
        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
        return torch.cat((pos_y, pos_x), dim=-1).permute(0, 3, 1, 2)


class GridSinePosition(nn.Module):
    def __init__(self, embedding_dim, temperature=10000.0):
        super().__init__()
        self.half = embedding_dim // 2
        self.temperature = temperature

    def forward(self, hidden, height, width):
        device = hidden.device
        rows = torch.arange(height, device=device, dtype=torch.float32).view(-1, 1).expand(height, width).flatten()
        cols = torch.arange(width, device=device, dtype=torch.float32).view(1, -1).expand(height, width).flatten()
        emb_rows = sinusoidal_embedding(rows, self.half, self.temperature, denominator=self.half // 2)
        emb_cols = sinusoidal_embedding(cols, self.half, self.temperature, denominator=self.half // 2)
        return torch.cat([emb_rows, emb_cols], dim=-1).unsqueeze(0).to(hidden.dtype)
