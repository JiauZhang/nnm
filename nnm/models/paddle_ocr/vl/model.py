import itertools
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.attention import RotarySelfAttention
from nnm.layers.embedding import merge_placeholders
from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import MRoPE
from nnm.layers.transformer import TransformerBlock
from nnm.pretrained import PretrainedModel

from .vision import PaddleOCRVLVisionTower


class PaddleOCRVLProjector(nn.Module):
    """Merges each spatial_merge_size x spatial_merge_size patch block and projects it to the text width."""

    def __init__(self, config):
        super().__init__()
        vision = config.vision_config
        self.merge_size = vision.spatial_merge_size
        self.hidden_size = vision.hidden_size
        merged = self.hidden_size * self.merge_size**2
        self.pre_norm = nn.LayerNorm(vision.hidden_size, eps=1e-5)
        self.linear_1 = nn.Linear(merged, merged, bias=True)
        self.linear_2 = nn.Linear(merged, config.text_config.hidden_size, bias=True)

    def forward(self, image_features, image_grid_thw):
        chunks = image_features.split([int(grid.prod()) for grid in image_grid_thw], dim=0)
        merged = []
        for feature, grid in zip(chunks, image_grid_thw):
            frames, height, width = (int(value) for value in grid)
            size = self.merge_size
            feature = self.pre_norm(feature)
            feature = feature.reshape(frames, height // size, size, width // size, size, -1).transpose(2, 3)
            feature = feature.reshape(-1, self.hidden_size * size * size)
            merged.append(self.linear_2(F.gelu(self.linear_1(feature))))
        return torch.cat(merged, dim=0)


class PaddleOCRVLTextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        norm_layer = partial(RMSNorm, eps=config.rms_norm_eps)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.hidden_size,
                    RotarySelfAttention(
                        config.hidden_size,
                        config.num_attention_heads,
                        config.num_key_value_heads,
                        head_dim=config.head_dim,
                        qkv_bias=False,
                        o_bias=False,
                        qk_norm=False,
                    ),
                    GatedMLP(config.hidden_size, config.intermediate_size),
                    norm_layer=norm_layer,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = norm_layer(config.hidden_size)

    def forward(self, inputs_embeds, rotary_embeddings, attn_mask=None, cache=None):
        hidden = inputs_embeds
        layers = cache.layers if cache is not None else [None] * len(self.layers)
        for layer, layer_cache in zip(self.layers, layers):
            hidden = layer(hidden, rotary_embeddings=rotary_embeddings, attn_mask=attn_mask, cache=layer_cache)
        return self.norm(hidden)


class PaddleOCRVL(PretrainedModel):
    module_name = "paddleocr_vl"

    def __init__(self, config):
        super().__init__()
        self.config = config
        text = config.text_config
        vision = config.vision_config
        self.visual = PaddleOCRVLVisionTower(vision)
        self.language_model = PaddleOCRVLTextModel(text)
        self.projector = PaddleOCRVLProjector(config)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.rotary = MRoPE(text.head_dim, text.rope_theta, text.rope_parameters["mrope_section"])
        self.image_token_id = config.image_token_id
        self.merge_size = vision.spatial_merge_size

    def get_image_features(self, pixel_values, image_grid_thw):
        return self.projector(self.visual(pixel_values, image_grid_thw), image_grid_thw)

    def vision_position_ids(self, start, grid):
        frames, height, width = (int(value) for value in grid)
        height, width = height // self.merge_size, width // self.merge_size
        patch_ids = torch.arange(frames * height * width) % (height * width)
        return (
            torch.stack(
                [
                    torch.arange(frames).repeat_interleave(height * width),
                    patch_ids // width,
                    patch_ids % width,
                ]
            )
            + start
        )

    def build_mrope_position_ids(self, input_ids, mm_token_type_ids, image_grid_thw):
        position_ids = torch.zeros(3, *input_ids.shape, dtype=torch.long, device=input_ids.device)
        grids = iter(image_grid_thw)
        for batch in range(input_ids.shape[0]):
            current = 0
            pieces = []
            for modality, group in itertools.groupby(mm_token_type_ids[batch].tolist()):
                length = len(list(group))
                if modality == 0:
                    pieces.append(torch.arange(length).view(1, -1).expand(3, -1) + current)
                    current += length
                else:
                    grid = next(grids)
                    pieces.append(self.vision_position_ids(current, grid))
                    current += max(int(grid[1]), int(grid[2])) // self.merge_size
            position_ids[:, batch] = torch.cat(pieces, dim=1)
        return position_ids

    def encode(self, input_ids, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None, attn_mask=None, cache=None):
        inputs_embeds = self.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            image_features = self.get_image_features(pixel_values, image_grid_thw)
            inputs_embeds = merge_placeholders(inputs_embeds, input_ids == self.image_token_id, image_features)
        start = cache.get_seq_length() if cache is not None else 0
        if mm_token_type_ids is not None and image_grid_thw is not None:
            position_ids = self.build_mrope_position_ids(input_ids, mm_token_type_ids, image_grid_thw) + start
        else:
            positions = torch.arange(start, start + inputs_embeds.shape[1], device=inputs_embeds.device)
            position_ids = positions.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        return self.language_model(inputs_embeds, self.rotary(position_ids), attn_mask=attn_mask, cache=cache)

    def forward(self, input_ids, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None, attn_mask=None, cache=None):
        hidden = self.encode(input_ids, pixel_values, image_grid_thw, mm_token_type_ids, attn_mask, cache)
        return self.lm_head(hidden)
