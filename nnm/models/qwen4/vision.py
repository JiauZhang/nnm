import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.rope import apply_rope_pairwise
from nnm.layers.vision.position import merge_position_ids


class Qwen4VisionPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel, stride=kernel, bias=True)

    def forward(self, hidden):
        target = self.proj.weight.dtype
        hidden = hidden.view(-1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size)
        return self.proj(hidden.to(target)).view(-1, self.embed_dim)


class Qwen4VisionRotary(nn.Module):
    def __init__(self, config):
        super().__init__()
        head_dim = config.hidden_size // config.num_heads
        spatial = head_dim // 2
        self.inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial, 2, dtype=torch.float) / spatial))

    def forward(self, positions):
        freqs = positions[..., None].float() * self.inv_freq
        cos = freqs.cos().flatten(1)
        sin = freqs.sin().flatten(1)
        return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)


class Qwen4VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=True)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.scale = self.head_dim**-0.5

    def forward(self, hidden, cos, sin, lengths):
        total = hidden.shape[0]
        query, key, value = self.qkv(hidden).view(total, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        query = apply_rope_pairwise(query, cos, sin, dim=1)
        key = apply_rope_pairwise(key, cos, sin, dim=1)
        output = torch.empty_like(query)
        start = 0
        for length in lengths.tolist():
            q = query[start : start + length].transpose(0, 1)[None]
            k = key[start : start + length].transpose(0, 1)[None]
            v = value[start : start + length].transpose(0, 1)[None]
            attended = F.scaled_dot_product_attention(q, k, v, scale=self.scale).transpose(1, 2)[0]
            output[start : start + length] = attended
            start += length
        return self.proj(output.flatten(1))


class Qwen4VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, hidden):
        return self.linear_fc2(F.gelu(self.linear_fc1(hidden), approximate="tanh"))


class Qwen4VisionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen4VisionAttention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.mlp = Qwen4VisionMLP(config)

    def forward(self, hidden, cos, sin, lengths):
        hidden = hidden + self.attn(self.norm1(hidden), cos, sin, lengths)
        return hidden + self.mlp(self.norm2(hidden))


class Qwen4VisionMerger(nn.Module):
    def __init__(self, config):
        super().__init__()
        merged = config.hidden_size * config.spatial_merge_size**2
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(merged, merged)
        self.linear_fc2 = nn.Linear(merged, config.out_hidden_size)

    def forward(self, hidden):
        return self.linear_fc2(F.gelu(self.linear_fc1(self.norm(hidden).view(-1, self.linear_fc1.in_features))))


class Qwen4VisionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = Qwen4VisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.grid_per_side = int(config.num_position_embeddings**0.5)
        self.rotary = Qwen4VisionRotary(config)
        self.blocks = nn.ModuleList([Qwen4VisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen4VisionMerger(config)

    def forward(self, pixel_values, grid_thw):
        hidden = self.patch_embed(pixel_values)
        positions = merge_position_ids(grid_thw, self.spatial_merge_size)
        cos, sin = self.rotary(positions)
        table = self.pos_embed.weight.view(self.grid_per_side, self.grid_per_side, -1).permute(2, 0, 1)[None]
        merge = self.spatial_merge_size
        pieces = []
        for frames, height, width in grid_thw.tolist():
            resized = F.interpolate(table.float(), size=(height // merge, width // merge), mode="bilinear", align_corners=True)[
                0
            ]
            block = resized.permute(1, 2, 0).repeat_interleave(merge, dim=0).repeat_interleave(merge, dim=1)
            pieces.append(block.reshape(height * width, -1).repeat(frames, 1))
        hidden = hidden + torch.cat(pieces, dim=0).to(hidden.dtype)
        lengths = grid_thw.prod(-1).to(torch.long)
        for block in self.blocks:
            hidden = block(hidden, cos, sin, lengths)
        return self.merger(hidden)
