import math

import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.norm import RMSNorm
from nnm.pretrained import PretrainedModel


class UmT5RelativeEmbedding(nn.Module):
    def __init__(self, num_buckets, num_heads, bidirectional=True, max_distance=128):
        super().__init__()
        self.num_buckets = num_buckets
        self.num_heads = num_heads
        self.bidirectional = bidirectional
        self.max_distance = max_distance
        self.embedding = nn.Embedding(num_buckets, num_heads)

    def _bucket(self, relative):
        buckets = self.num_buckets
        if self.bidirectional:
            buckets = buckets // 2
            offset = (relative > 0).long() * buckets
            relative = relative.abs()
        else:
            offset = torch.zeros_like(relative)
            relative = -torch.min(relative, torch.zeros_like(relative))
        max_exact = buckets // 2
        large = (
            max_exact
            + (torch.log(relative.float() / max_exact) / math.log(self.max_distance / max_exact) * (buckets - max_exact)).long()
        )
        large = torch.min(large, torch.full_like(large, buckets - 1))
        return offset + torch.where(relative < max_exact, relative, large)

    def forward(self, query_length, key_length):
        device = self.embedding.weight.device
        relative = torch.arange(key_length, device=device).unsqueeze(0) - torch.arange(query_length, device=device).unsqueeze(1)
        buckets = self._bucket(relative)
        return self.embedding(buckets).permute(2, 0, 1).unsqueeze(0).contiguous()


class UmT5Attention(nn.Module):
    def __init__(self, dim, dim_attn, num_heads):
        super().__init__()
        self.heads = num_heads
        self.head_dim = dim_attn // num_heads
        self.q = nn.Linear(dim, dim_attn, bias=False)
        self.k = nn.Linear(dim, dim_attn, bias=False)
        self.v = nn.Linear(dim, dim_attn, bias=False)
        self.o = nn.Linear(dim_attn, dim, bias=False)

    def forward(self, hidden, mask=None, position_bias=None):
        batch = hidden.shape[0]
        query = self.q(hidden).view(batch, -1, self.heads, self.head_dim)
        key = self.k(hidden).view(batch, -1, self.heads, self.head_dim)
        value = self.v(hidden).view(batch, -1, self.heads, self.head_dim)
        bias = hidden.new_zeros(batch, self.heads, query.shape[1], key.shape[1])
        if position_bias is not None:
            bias = bias + position_bias
        if mask is not None:
            mask = mask.view(batch, 1, 1, -1) if mask.ndim == 2 else mask.unsqueeze(1)
            bias = bias.masked_fill(mask == 0, torch.finfo(hidden.dtype).min)
        scores = torch.einsum("binc,bjnc->bnij", query, key) + bias
        weights = F.softmax(scores.float(), dim=-1).type_as(scores)
        out = torch.einsum("bnij,bjnc->binc", weights, value)
        return self.o(out.reshape(batch, -1, self.heads * self.head_dim))


class UmT5FeedForward(nn.Module):
    def __init__(self, dim, dim_ffn):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim, dim_ffn, bias=False), nn.GELU(approximate="tanh"))
        self.fc1 = nn.Linear(dim, dim_ffn, bias=False)
        self.fc2 = nn.Linear(dim_ffn, dim, bias=False)

    def forward(self, hidden):
        return self.fc2(self.fc1(hidden) * self.gate(hidden))


class UmT5Block(nn.Module):
    def __init__(self, dim, dim_attn, dim_ffn, num_heads, num_buckets, shared_pos=False, max_distance=128):
        super().__init__()
        self.shared_pos = shared_pos
        self.norm1 = RMSNorm(dim, eps=1e-6)
        self.attn = UmT5Attention(dim, dim_attn, num_heads)
        self.norm2 = RMSNorm(dim, eps=1e-6)
        self.ffn = UmT5FeedForward(dim, dim_ffn)
        self.pos_embedding = (
            None if shared_pos else UmT5RelativeEmbedding(num_buckets, num_heads, bidirectional=True, max_distance=max_distance)
        )

    def forward(self, hidden, mask=None, position_bias=None):
        bias = position_bias if self.shared_pos else self.pos_embedding(hidden.shape[1], hidden.shape[1])
        hidden = hidden + self.attn(self.norm1(hidden), mask=mask, position_bias=bias)
        return hidden + self.ffn(self.norm2(hidden))


class UmT5Encoder(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.shared_pos = config.get("shared_pos", False)
        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        self.pos_embedding = (
            UmT5RelativeEmbedding(config.num_buckets, config.num_heads, bidirectional=True, max_distance=config.max_distance)
            if self.shared_pos
            else None
        )
        self.blocks = nn.ModuleList(
            UmT5Block(
                config.dim,
                config.dim_attn,
                config.dim_ffn,
                config.num_heads,
                config.num_buckets,
                shared_pos=self.shared_pos,
                max_distance=config.get("max_distance", 128),
            )
            for _ in range(config.num_layers)
        )
        self.norm = RMSNorm(config.dim, eps=1e-6)

    def forward(self, input_ids, attention_mask=None):
        hidden = self.token_embedding(input_ids)
        bias = self.pos_embedding(hidden.shape[1], hidden.shape[1]) if self.shared_pos else None
        mask = None
        if attention_mask is not None:
            mask = attention_mask
        for block in self.blocks:
            hidden = block(hidden, mask=mask, position_bias=bias)
        return self.norm(hidden)
