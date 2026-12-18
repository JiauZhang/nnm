import math

import torch
from torch import nn


def sinusoidal_embedding(
    positions, dim, base=10000.0, *, denominator=None, interleaved=False, cos_first=False, dtype=torch.float32
):
    half = dim // 2
    denominator = half if denominator is None else denominator
    inv_freq = torch.exp(-math.log(base) / denominator * torch.arange(half, dtype=dtype, device=positions.device))
    angles = positions.to(dtype)[:, None] * inv_freq[None]
    if interleaved:
        return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(-2)
    if cos_first:
        return torch.cat([angles.cos(), angles.sin()], dim=-1)
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, length, dim, base=10000.0, *, denominator=None, interleaved=False):
        super().__init__()
        embedding = sinusoidal_embedding(torch.arange(length), dim, base, denominator=denominator, interleaved=interleaved)
        self.register_buffer("positional_embedding", embedding, persistent=False)
