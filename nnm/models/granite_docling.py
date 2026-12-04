import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from nnm.layers.attention import RotarySelfAttention, SelfAttention
from nnm.layers.grid import PatchEmbed2D
from nnm.layers.mlp import GatedMLP, MLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE, rotary_inv_freq
from nnm.layers.sinusoidal import sinusoidal_embedding
from nnm.layers.transformer import TransformerBlock
from nnm.pretrained import PretrainedModel


class GraniteDocling2DPositionEmbedding(nn.Module):
    def __init__(self, dim, grid_size):
        super().__init__()
        rows = torch.arange(grid_size).view(-1, 1).expand(grid_size, grid_size).flatten()
        cols = torch.arange(grid_size).view(1, -1).expand(grid_size, grid_size).flatten()
        position = torch.cat(
            [
                sinusoidal_embedding(cols, dim // 2, 10000.0, denominator=dim // 4),
                sinusoidal_embedding(rows, dim // 2, 10000.0, denominator=dim // 4),
            ],
            dim=-1,
        )
        self.register_buffer("position", position, persistent=False)

    def forward(self, hidden):
        return hidden + self.position.to(hidden.dtype)


class GraniteDoclingTextBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = RotarySelfAttention(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            scale=config.attention_multiplier,
        )
        self.mlp = GatedMLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.residual_multiplier = config.residual_multiplier

    def forward(self, hidden, rotary_embeddings, attn_mask=None, cache=None, deepstack=None):
        residual = hidden
        hidden = (
            residual
            + self.self_attn(self.input_layernorm(hidden), rotary_embeddings, cache=cache, attn_mask=attn_mask)
            * self.residual_multiplier
        )
        if deepstack is not None:
            hidden = hidden + deepstack
        residual = hidden
        return residual + self.mlp(self.post_attention_layernorm(hidden)) * self.residual_multiplier


class GraniteDoclingTextTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([GraniteDoclingTextBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RoPE(
            rotary_inv_freq(config.hidden_size // config.num_attention_heads, config.rope_parameters["rope_theta"])
        )
        self.embedding_multiplier = config.embedding_multiplier
        self.deepstack_indexes = config.get("deepstack_visual_indexes", [])

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        attn_mask=None,
        cache=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden = inputs_embeds * self.embedding_multiplier
        if position_ids is None:
            position_ids = torch.arange(hidden.shape[1], device=hidden.device).view(1, -1)
        rotary_embeddings = self.rotary_emb(position_ids)
        deepstacks = dict(zip(self.deepstack_indexes, deepstack_visual_embeds or []))
        for index, layer in enumerate(self.layers):
            deepstack = None
            if index in deepstacks and visual_pos_masks is not None:
                deepstack = torch.zeros_like(hidden)
                deepstack[visual_pos_masks] = deepstacks[index].to(hidden.dtype)
            hidden = layer(hidden, rotary_embeddings, attn_mask, cache, deepstack)
        return self.norm(hidden)


class GraniteDoclingVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_embedding = PatchEmbed2D(
            kernel_size=config.patch_size,
            in_channels=config.num_channels,
            embed_dim=config.hidden_size,
            bias=True,
            norm=False,
        )
        self.position_embedding = nn.Embedding((config.image_size // config.patch_size) ** 2, config.hidden_size)
        self.register_buffer("position_ids", torch.arange(self.position_embedding.num_embeddings).view(1, -1), persistent=False)

    def forward(self, pixel_values):
        patches, _ = self.patch_embedding(pixel_values)
        return patches + self.position_embedding(self.position_ids)


class GraniteDoclingDeepStackMerger(nn.Module):
    def __init__(self, config, scale_factor):
        super().__init__()
        dim = config.hidden_size * scale_factor**2
        self.layer_norm = nn.LayerNorm(dim)
        self.linear_1 = nn.Linear(dim, config.out_hidden_size)
        self.linear_2 = nn.Linear(config.out_hidden_size, config.out_hidden_size)

    def forward(self, hidden):
        return self.linear_2(F.gelu(self.linear_1(self.layer_norm(hidden))))


class GraniteDoclingConnectorPath(nn.Module):
    def __init__(self, config, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor
        side = config.image_size // config.patch_size
        self.projection = nn.Linear(config.hidden_size * scale_factor**2, config.out_hidden_size, bias=False)
        self.position = GraniteDocling2DPositionEmbedding(config.out_hidden_size, side // scale_factor)
        self.deepstack_mergers = nn.ModuleList(
            [GraniteDoclingDeepStackMerger(config, scale_factor) for _ in config.deepstack_visual_indexes]
        )

    def pixel_shuffle(self, hidden, scale):
        batch, seq_len, dim = hidden.shape
        side = math.isqrt(seq_len)
        hidden = hidden.view(batch, side, side // scale, dim * scale).permute(0, 2, 1, 3)
        hidden = hidden.reshape(batch, side // scale, side // scale, dim * scale * scale)
        return hidden.permute(0, 2, 1, 3).reshape(batch, seq_len // (scale * scale), dim * scale * scale)

    def forward(self, hidden, deepstacks):
        hidden = self.position(self.projection(self.pixel_shuffle(hidden, self.scale_factor)))
        features = [
            merger(self.pixel_shuffle(deep.contiguous(), self.scale_factor)).flatten(0, 1)
            for merger, deep in zip(self.deepstack_mergers, deepstacks)
        ]
        return hidden, features


class GraniteDoclingConnector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_in = nn.LayerNorm(config.hidden_size)
        self.coarse = GraniteDoclingConnectorPath(config, config.scale_factor)
        self.fine = GraniteDoclingConnectorPath(config, config.scale_factor // 2) if config.use_fine_route else None
        self.ln_mid = nn.LayerNorm(config.out_hidden_size)
        self.mlp_fc2 = nn.Linear(config.out_hidden_size, config.out_hidden_size, bias=False)
        self.ln_out = nn.LayerNorm(config.out_hidden_size)

    def forward(self, hidden, deepstacks, fine=False):
        path = self.fine if fine else self.coarse
        hidden, features = path(self.ln_in(hidden), deepstacks)
        return self.ln_out(self.mlp_fc2(F.gelu(self.ln_mid(hidden)))), features


class GraniteDoclingDensityRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.vision_config.hidden_size
        self.att = nn.Linear(dim, 1)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, config.density_router_hidden_size)
        self.fc2 = nn.Linear(config.density_router_hidden_size, 1)

    def forward(self, hidden, index, batch_size):
        weights = self.att(self.norm(hidden)).squeeze(-1).softmax(0).unsqueeze(-1)
        pooled = hidden.new_zeros(batch_size, hidden.shape[-1])
        pooled.index_add_(0, index, hidden * weights)
        return self.fc2(F.gelu(self.fc1(pooled))).squeeze(-1)


class GraniteDoclingVisionTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = GraniteDoclingVisionEmbeddings(config)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.hidden_size,
                    SelfAttention(config.hidden_size, config.num_attention_heads, causal=False, qkv_bias=True, o_bias=True),
                    MLP(config.hidden_size, config.intermediate_size, config.hidden_act, bias=True),
                    norm_layer=partial(nn.LayerNorm, eps=config.layer_norm_eps),
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.connector = GraniteDoclingConnector(config)
        self.deepstack_indexes = config.deepstack_visual_indexes

    def encode(self, pixel_values):
        hidden = self.embeddings(pixel_values)
        deepstacks = []
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden)
            if index in self.deepstack_indexes:
                deepstacks.append(hidden)
        return self.post_layernorm(hidden), deepstacks

    def forward(self, pixel_values, fine=False):
        hidden, deepstacks = self.encode(pixel_values)
        return self.connector(hidden, deepstacks, fine)


class GraniteDoclingModel(PretrainedModel):
    module_name = "granite_docling"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vision_tower = GraniteDoclingVisionTower(config.vision_config)
        self.text_tower = GraniteDoclingTextTower(config.text_config)
        self.density_router = GraniteDoclingDensityRouter(config) if config.get("density_router_hidden_size") else None
        self.image_token_id = config.image_token_id
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.lm_head.weight = self.text_tower.embed_tokens.weight

    def encode(
        self,
        input_ids=None,
        inputs_embeds=None,
        pixel_values=None,
        position_ids=None,
        attn_mask=None,
        cache=None,
        fine=False,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.text_tower.embed_tokens(input_ids)
        visual_pos_masks = None
        deepstacks = None
        if pixel_values is not None:
            image_features, deepstacks = self.vision_tower(pixel_values, fine)
            visual_pos_masks = input_ids == self.image_token_id
            inputs_embeds = inputs_embeds.masked_scatter(visual_pos_masks.unsqueeze(-1), image_features)
        return self.text_tower(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attn_mask=attn_mask,
            cache=cache,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstacks,
        )

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        pixel_values=None,
        position_ids=None,
        attn_mask=None,
        cache=None,
        fine=False,
    ):
        hidden = self.encode(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            position_ids=position_ids,
            attn_mask=attn_mask,
            cache=cache,
            fine=fine,
        )
        return self.lm_head(hidden) / self.config.text_config.logits_scaling
