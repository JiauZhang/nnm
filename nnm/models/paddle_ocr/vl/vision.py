from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.attention import RotarySelfAttention
from nnm.layers.grid import PatchEmbed2D
from nnm.layers.mlp import MLP
from nnm.layers.rope import RoPE2D, rotary_inv_freq
from nnm.layers.transformer import TransformerBlock


class PaddleOCRVLVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_patches_per_side = config.image_size // config.patch_size
        self.patch_embedding = PatchEmbed2D(
            kernel_size=config.patch_size,
            in_channels=config.num_channels,
            embed_dim=config.hidden_size,
            bias=True,
            norm=False,
        )
        self.position_embedding = nn.Embedding(self.num_patches_per_side**2, config.hidden_size)

    def interpolate_pos_encoding(self, height, width):
        weight = self.position_embedding.weight.unsqueeze(0)
        weight = weight.reshape(1, self.num_patches_per_side, self.num_patches_per_side, -1).permute(0, 3, 1, 2)
        weight = F.interpolate(weight, size=(height, width), mode="bilinear", align_corners=False)
        weight = weight.permute(0, 2, 3, 1)
        return weight.reshape(1, -1, weight.shape[-1])

    def forward(self, pixel_values, image_grid_thw):
        patches, _ = self.patch_embedding(pixel_values)
        patches = patches.flatten(1)
        chunks = []
        start = 0
        for frames, height, width in image_grid_thw.tolist():
            end = start + frames * height * width
            position = self.interpolate_pos_encoding(height, width).squeeze(0).repeat(frames, 1)
            chunks.append(patches[start:end] + position)
            start = end
        return torch.cat(chunks, dim=0)


class PaddleOCRVLVisionTower(nn.Module):
    """Patch encoder over packed pages. Positions come from a learnable grid plus axial 2D RoPE."""

    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        head_dim = hidden // config.num_attention_heads
        self.embeddings = PaddleOCRVLVisionEmbeddings(config)
        self.rotary = RoPE2D([rotary_inv_freq(head_dim // 2, 10000.0)] * 2)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    hidden,
                    RotarySelfAttention(
                        hidden,
                        config.num_attention_heads,
                        head_dim=head_dim,
                        qkv_bias=True,
                        o_bias=True,
                        causal=False,
                    ),
                    MLP(hidden, config.intermediate_size, activation=config.hidden_act),
                    norm_layer=partial(nn.LayerNorm, eps=config.layer_norm_eps),
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.post_layernorm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)

    def patch_positions(self, image_grid_thw):
        positions = []
        for frames, height, width in image_grid_thw.tolist():
            rows = torch.arange(height, device=image_grid_thw.device).view(height, 1).expand(height, width).flatten()
            cols = torch.arange(width, device=image_grid_thw.device).view(1, width).expand(height, width).flatten()
            positions.append(torch.stack([rows, cols], dim=-1).repeat(frames, 1))
        return torch.cat(positions, dim=0)

    def forward(self, pixel_values, image_grid_thw):
        hidden = self.embeddings(pixel_values, image_grid_thw)
        lengths = (image_grid_thw[:, 1] * image_grid_thw[:, 2]).repeat_interleave(image_grid_thw[:, 0]).tolist()
        rotary = self.rotary(self.patch_positions(image_grid_thw))
        hidden = hidden.unsqueeze(0)
        for layer in self.layers:
            hidden = layer(hidden, rotary_embeddings=rotary, lengths=lengths)
        return self.post_layernorm(hidden).squeeze(0)
