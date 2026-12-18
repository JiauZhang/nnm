import math
from typing import NamedTuple

import torch

from nnm.layers.rope import apply_rope


class RotaryPhases(NamedTuple):
    cos: torch.Tensor
    sin: torch.Tensor
    widths: tuple[int, ...]


def _rope_frequency(pair, width, mode):
    if mode == "exp2":
        return torch.exp2(-16.0 * pair / width)
    if mode == "pow":
        return 1.0 / torch.pow(torch.tensor(256.0, dtype=pair.dtype), 2.0 * pair / width)
    return torch.exp(-2.0 * pair / width * math.log(256.0))


def video_rotary(grids, start, head_dim, mode="exp2"):
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    cosine, sine = [], []
    frame_start = start
    for frames, height, width in grids:
        if frames * height * width == 0:
            cosine.append(torch.zeros(0, head_dim // 2))
            sine.append(torch.zeros(0, head_dim // 2))
            continue
        for frame in range(frames):
            axes = (
                torch.full((height * width,), frame + frame_start, dtype=torch.float32),
                torch.arange(height).repeat_interleave(width).float(),
                torch.arange(width).repeat(height).float(),
            )
            table_cos = torch.zeros(height * width, head_dim // 2)
            table_sin = torch.zeros(height * width, head_dim // 2)
            offset = 0
            for axis, size in zip(axes, widths):
                pairs = torch.arange(size // 2, dtype=torch.float32)
                angle = axis[:, None] * _rope_frequency(pairs, size, mode)[None]
                table_cos[:, offset : offset + size // 2] = angle.cos()
                table_sin[:, offset : offset + size // 2] = angle.sin()
                offset += size // 2
            cosine.append(table_cos)
            sine.append(table_sin)
        frame_start += frames
    return RotaryPhases(torch.cat(cosine, 0), torch.cat(sine, 0), widths)


def temporal_rotary(start, length, dim, mode="pow", interpolation=1.0):
    pairs = torch.arange(dim // 2, dtype=torch.float32)
    position = (torch.arange(length, dtype=torch.float32) + start) / interpolation
    angle = position[:, None] * _rope_frequency(pairs, dim, mode)[None]
    return RotaryPhases(angle.cos(), angle.sin(), (dim,))


def apply_rotary(hidden, phases):
    cosine, sine, widths = phases
    output = hidden.clone()
    start = 0
    for width in widths:
        half = width // 2
        cos = cosine[:, start // 2 : start // 2 + half]
        sin = sine[:, start // 2 : start // 2 + half]
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        output[..., start : start + width] = apply_rope(hidden[..., start : start + width], cos, sin, dim=1)
        start += width
    return output
