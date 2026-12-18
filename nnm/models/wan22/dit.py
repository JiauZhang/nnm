import math

import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.norm import FP32LayerNorm, RMSNorm
from nnm.layers.sinusoidal import sinusoidal_embedding
from nnm.pretrained import PretrainedModel


def sinusoidal_embedding_1d(dim, position):
    return sinusoidal_embedding(position, dim, cos_first=True, dtype=torch.float64)


def rope_params(max_seq_len, dim, theta=10000.0):
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
    )
    return torch.polar(torch.ones_like(freqs), freqs)


def rope_apply(hidden, grid_sizes, freqs):
    heads, half_dim = hidden.size(2), hidden.size(3) // 2
    freqs = freqs.split([half_dim - 2 * (half_dim // 3), half_dim // 3, half_dim // 3], dim=1)
    outputs = []
    for index, (frames, height, width) in enumerate(grid_sizes.tolist()):
        seq_len = frames * height * width
        x_i = torch.view_as_complex(hidden[index, :seq_len].to(torch.float64).reshape(seq_len, heads, -1, 2))
        table = torch.cat(
            [
                freqs[0][:frames].view(frames, 1, 1, -1).expand(frames, height, width, -1),
                freqs[1][:height].view(1, height, 1, -1).expand(frames, height, width, -1),
                freqs[2][:width].view(1, 1, width, -1).expand(frames, height, width, -1),
            ],
            dim=-1,
        ).reshape(seq_len, 1, -1)
        rotated = torch.view_as_real(x_i * table).flatten(2)
        outputs.append(torch.cat([rotated, hidden[index, seq_len:]]))
    return torch.stack(outputs).float()


class WanSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, qk_norm=True, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def _split(self, hidden):
        batch, length = hidden.shape[:2]
        return hidden.view(batch, length, self.num_heads, self.head_dim)

    def forward(self, hidden, grid_sizes, freqs):
        batch, length = hidden.shape[:2]
        query = self._split(self.norm_q(self.q(hidden)))
        key = self._split(self.norm_k(self.k(hidden)))
        value = self._split(self.v(hidden))
        query = rope_apply(query, grid_sizes, freqs).type_as(value)
        key = rope_apply(key, grid_sizes, freqs).type_as(value)
        out = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        out = out.transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)
        return self.o(out)


class WanCrossAttention(WanSelfAttention):
    def forward(self, hidden, context):
        batch, length = hidden.shape[:2]
        query = self._split(self.norm_q(self.q(hidden)))
        key = self._split(self.norm_k(self.k(context)))
        value = self._split(self.v(context))
        out = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        out = out.transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)
        return self.o(out)


class WanAttentionBlock(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, qk_norm=True, cross_attn_norm=True, eps=1e-6):
        super().__init__()
        self.norm1 = FP32LayerNorm(dim, eps=eps)
        self.self_attn = WanSelfAttention(dim, num_heads, qk_norm, eps)
        self.norm3 = FP32LayerNorm(dim, eps=eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanCrossAttention(dim, num_heads, qk_norm, eps)
        self.norm2 = FP32LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, hidden, e, grid_sizes, freqs, context):
        e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        shift, scale, gate = e[0].squeeze(2), e[1].squeeze(2), e[2].squeeze(2)
        normalized = self.norm1(hidden).float() * (1 + scale) + shift
        attended = self.self_attn(normalized.type_as(hidden), grid_sizes, freqs)
        hidden = (hidden.float() + attended.float() * gate).type_as(hidden)
        hidden = hidden + self.cross_attn(self.norm3(hidden), context)
        shift, scale, gate = e[3].squeeze(2), e[4].squeeze(2), e[5].squeeze(2)
        normalized = self.norm2(hidden).float() * (1 + scale) + shift
        feed = self.ffn(normalized.type_as(hidden))
        return (hidden.float() + feed.float() * gate).type_as(hidden)


class WanHead(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.out_dim = out_dim
        self.norm = FP32LayerNorm(dim, eps=eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, hidden, e):
        modulation = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
        shift, scale = modulation[0].squeeze(2), modulation[1].squeeze(2)
        return self.head(self.norm(hidden) * (1 + scale) + shift)


class Wan22Model(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_size = tuple(config.patch_size)
        self.text_len = config.text_len
        self.in_dim = config.in_dim
        self.dim = config.dim
        self.out_dim = config.out_dim
        self.num_heads = config.num_heads
        self.eps = config.eps
        self.patch_embedding = nn.Conv3d(config.in_dim, config.dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(config.text_dim, config.dim), nn.GELU(approximate="tanh"), nn.Linear(config.dim, config.dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(config.freq_dim, config.dim), nn.SiLU(), nn.Linear(config.dim, config.dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(config.dim, config.dim * 6))
        self.blocks = nn.ModuleList(
            WanAttentionBlock(
                config.dim,
                config.ffn_dim,
                config.num_heads,
                qk_norm=config.get("qk_norm", True),
                cross_attn_norm=config.get("cross_attn_norm", True),
                eps=config.eps,
            )
            for _ in range(config.num_layers)
        )
        self.head = WanHead(config.dim, config.out_dim, self.patch_size, config.eps)
        head_dim = config.dim // config.num_heads
        self.freqs = torch.cat(
            [
                rope_params(1024, head_dim - 4 * (head_dim // 6)),
                rope_params(1024, 2 * (head_dim // 6)),
                rope_params(1024, 2 * (head_dim // 6)),
            ],
            dim=1,
        )

    def forward(self, hidden_states, timestep, context):
        if timestep.dim() == 1:
            timestep = timestep[:, None]
        batch = hidden_states.shape[0]
        tokens = self.patch_embedding(hidden_states)
        grid_sizes = torch.tensor([tokens.shape[2:]], dtype=torch.long).expand(batch, -1).contiguous()
        hidden = tokens.flatten(2).transpose(1, 2)
        length = hidden.shape[1]
        timestep = timestep.expand(batch, length)
        time = self.time_embedding(sinusoidal_embedding_1d(self.time_embedding[0].in_features, timestep.flatten()).float())
        time = time.unflatten(0, (batch, length))
        e0 = self.time_projection(time).unflatten(2, (6, self.dim))
        context = self.text_embedding(self._pad_context(context))
        freqs = self.freqs.to(hidden.device)
        for block in self.blocks:
            hidden = block(hidden, e0, grid_sizes, freqs, context)
        output = self.head(hidden, time)
        return self.unpatchify(output, grid_sizes)

    def _pad_context(self, context):
        if context.shape[1] > self.text_len:
            raise ValueError(f"context has {context.shape[1]} tokens, the model expects at most {self.text_len}")
        pad = context.new_zeros(context.shape[0], self.text_len - context.shape[1], context.shape[2])
        return torch.cat([context, pad], dim=1)

    def unpatchify(self, hidden, grid_sizes):
        patch_t, patch_h, patch_w = self.patch_size
        videos = []
        for index, (frames, height, width) in enumerate(grid_sizes.tolist()):
            u = hidden[index, : frames * height * width].view(frames, height, width, patch_t, patch_h, patch_w, self.out_dim)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            videos.append(u.reshape(self.out_dim, frames * patch_t, height * patch_h, width * patch_w))
        return torch.stack(videos)
