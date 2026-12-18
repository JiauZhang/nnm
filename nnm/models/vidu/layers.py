import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.dit import timestep_embedding
from nnm.layers.norm import RMSNorm


class Int8Linear(nn.Module):
    def __init__(self, in_features, out_features, group_size=64, bias=False):
        super().__init__()
        if in_features % group_size:
            raise ValueError("in_features must be divisible by group_size")
        self.register_buffer("weight", torch.randint(-127, 128, (out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.full((out_features, in_features // group_size), 0.01))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

    def dequantize(self):
        out_features, in_features = self.weight.shape
        groups = self.weight_scale.shape[1]
        tiles = self.weight.to(torch.float32).view(out_features, groups, in_features // groups)
        return (tiles * self.weight_scale[..., None]).reshape(out_features, in_features)

    def forward(self, hidden):
        output = F.linear(hidden.float(), self.dequantize()).to(hidden.dtype)
        return output if self.bias is None else output + self.bias


def scaled_attention(query, keys, values):
    if not isinstance(keys, (list, tuple)):
        keys, values = [keys], [values]
    q = query.transpose(0, 1)[None]
    k = torch.cat(list(keys), 0).transpose(0, 1)[None]
    v = torch.cat(list(values), 0).transpose(0, 1)[None]
    out = F.scaled_dot_product_attention(q, k, v)
    return out[0].transpose(0, 1).flatten(1).contiguous()


def split_qkv(projection, heads, head_dim, bias=None):
    projected = projection if bias is None else projection + bias
    return projected.unflatten(-1, (heads, 3, head_dim)).unbind(-2)


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden)
        self.linear2 = nn.Linear(hidden, hidden)

    def forward(self, time):
        features = timestep_embedding(time * 1000, 256).to(self.linear1.weight)
        return self.linear2(F.silu(self.linear1(features)))


class AdaLN(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden, 4 * hidden)

    def forward(self, time):
        scale, gate, mlp_scale, mlp_gate = self.modulate_proj(F.silu(time)).chunk(4, dim=-1)
        return scale, gate.tanh(), mlp_scale, mlp_gate.tanh()


def modulation_buffer(adaln, time):
    values = torch.cat(adaln(time), 0).float()
    values[0] += 1
    values[2] += 1
    return values


class FusedGatedMLP(nn.Module):
    def __init__(self, linear_fc1, linear_fc2):
        super().__init__()
        self.linear_fc1 = linear_fc1
        self.linear_fc2 = linear_fc2

    def forward(self, hidden):
        gate, up = self.linear_fc1(hidden).chunk(2, dim=-1)
        return self.linear_fc2((F.silu(gate.float()) * up.float()).to(hidden.dtype))


class GatedMLP(FusedGatedMLP):
    def __init__(self, hidden, ffn):
        super().__init__(nn.Linear(hidden, 2 * ffn, bias=False), nn.Linear(ffn, hidden, bias=False))


class RefinerMLP(FusedGatedMLP):
    def __init__(self, hidden, ffn):
        super().__init__(Int8Linear(hidden, 2 * ffn, group_size=128), Int8Linear(ffn, hidden, group_size=64))


class FinalLayer(nn.Module):
    def __init__(self, hidden, channels):
        super().__init__()
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden))
        self.linear = nn.Linear(hidden, channels)
        self.norm = RMSNorm(hidden, eps=1e-6, affine=False)

    def precompute_adaln(self, embeddings):
        values = torch.cat([1 + self.adaln_modulation(time).float() for time in embeddings])
        self.register_buffer("scale", values, persistent=False)

    def forward(self, video, selector):
        hidden = self.norm(video.float()) * self.scale[selector]
        return self.linear(hidden.to(video.dtype))
