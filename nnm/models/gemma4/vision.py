import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.activation import get_activation
from nnm.layers.attention import causal_attention
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import rotate_half
from nnm.models.gemma4.common import Gemma4ClippableLinear


class Gemma4VisionPatchEmbedder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size
        self.position_embedding_size = config.position_embedding_size
        self.input_proj = nn.Linear(3 * self.patch_size**2, self.hidden_size, bias=False)
        self.position_embedding_table = nn.Parameter(torch.ones(2, self.position_embedding_size, self.hidden_size))

    def _position_embeddings(self, pixel_position_ids, padding_positions):
        clamped = pixel_position_ids.clamp(min=0)
        x_emb = F.embedding(clamped[..., 0], self.position_embedding_table[0])
        y_emb = F.embedding(clamped[..., 1], self.position_embedding_table[1])
        embeddings = x_emb + y_emb
        return torch.where(padding_positions.unsqueeze(-1), 0.0, embeddings)

    def forward(self, pixel_values, pixel_position_ids, padding_positions):
        pixel_values = 2 * (pixel_values - 0.5)
        dtype = self.input_proj.weight.dtype
        if dtype.is_floating_point:
            pixel_values = pixel_values.to(dtype)
        return self.input_proj(pixel_values) + self._position_embeddings(pixel_position_ids, padding_positions)


class Gemma4VisionPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.root_hidden_size = self.hidden_size**0.5

    def _avg_pool_by_positions(self, hidden_states, pixel_position_ids, length):
        input_seq_len = hidden_states.shape[1]
        k = int((input_seq_len // length) ** 0.5)
        if k**2 * length != input_seq_len:
            raise ValueError(f"cannot pool {input_seq_len} patches to {length} with square kernel k={k}")
        clamped = pixel_position_ids.clamp(min=0)
        max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kernel_idxs = torch.div(clamped, k, rounding_mode="floor")
        kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]
        weights = F.one_hot(kernel_idxs.long(), length).float() / (k**2)
        output = weights.transpose(1, 2) @ hidden_states.float()
        mask = torch.logical_not((weights == 0).all(dim=1))
        return output.to(hidden_states.dtype), mask

    def forward(self, hidden_states, pixel_position_ids, padding_positions, output_length):
        if output_length > hidden_states.shape[1]:
            raise ValueError("cannot output more soft tokens than patches")
        hidden_states = hidden_states.masked_fill(padding_positions.unsqueeze(-1), 0.0)
        if hidden_states.shape[1] != output_length:
            hidden_states, padding_positions = self._avg_pool_by_positions(hidden_states, pixel_position_ids, output_length)
        return hidden_states.float() * self.root_hidden_size, padding_positions


class Gemma4VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = Gemma4ClippableLinear(config, config.hidden_size, config.intermediate_size)
        self.up_proj = Gemma4ClippableLinear(config, config.hidden_size, config.intermediate_size)
        self.down_proj = Gemma4ClippableLinear(config, config.intermediate_size, config.hidden_size)
        self.act_fn = get_activation(config.hidden_activation)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Gemma4VisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        base = config.rope_parameters["rope_theta"]
        spatial_dim = config.head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids):
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=position_ids.device)
        cos = freqs.cos()
        sin = freqs.sin()
        return torch.cat([cos[:, :, 0], cos[:, :, 0], cos[:, :, 1], cos[:, :, 1]], dim=-1), torch.cat(
            [sin[:, :, 0], sin[:, :, 0], sin[:, :, 1], sin[:, :, 1]], dim=-1
        )


def apply_multidimensional_rope(x, cos, sin, position_ids):
    ndim = position_ids.shape[-1]
    channels = 2 * (x.shape[-1] // (2 * ndim))
    parts = []
    for index in range(ndim):
        start = index * channels
        chunk = x[..., start : start + channels]
        c = cos[..., start : start + channels].unsqueeze(2)
        s = sin[..., start : start + channels].unsqueeze(2)
        parts.append(chunk * c + rotate_half(chunk) * s)
    return torch.cat(parts, dim=-1)


class Gemma4VisionAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.q_proj = Gemma4ClippableLinear(config, config.hidden_size, config.num_attention_heads * self.head_dim)
        self.k_proj = Gemma4ClippableLinear(config, config.hidden_size, config.num_key_value_heads * self.head_dim)
        self.v_proj = Gemma4ClippableLinear(config, config.hidden_size, config.num_key_value_heads * self.head_dim)
        self.o_proj = Gemma4ClippableLinear(config, config.num_attention_heads * self.head_dim, config.hidden_size)
        eps = config.rms_norm_eps
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)
        self.v_norm = RMSNorm(self.head_dim, eps=eps, affine=False)

    def forward(self, hidden_states, position_embeddings, attention_mask, position_ids):
        input_shape = hidden_states.shape[:-1]
        shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        query = apply_multidimensional_rope(self.q_norm(self.q_proj(hidden_states).view(shape)), cos, sin, position_ids)
        key = apply_multidimensional_rope(self.k_norm(self.k_proj(hidden_states).view(shape)), cos, sin, position_ids)
        value = self.v_norm(self.v_proj(hidden_states).view(shape))
        query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        output = causal_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            scale=1.0,
            dropout_p=self.attention_dropout if self.training else 0.0,
            causal=False,
        )
        return self.o_proj(output.reshape(*input_shape, -1).contiguous())


class Gemma4VisionEncoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Gemma4VisionAttention(config, layer_idx)
        self.mlp = Gemma4VisionMLP(config)
        eps = config.rms_norm_eps
        self.input_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, position_ids):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.post_attention_layernorm(
            self.self_attn(hidden_states, position_embeddings, attention_mask, position_ids)
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.post_feedforward_layernorm(self.mlp(hidden_states))
        return residual + hidden_states


class Gemma4VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rotary_emb = Gemma4VisionRotaryEmbedding(config)
        self.layers = nn.ModuleList([Gemma4VisionEncoderLayer(config, i) for i in range(config.num_hidden_layers)])

    def forward(self, inputs_embeds, attention_mask, pixel_position_ids):
        batch_size, seq_len = attention_mask.shape
        invalid = ~attention_mask.bool()
        mask = invalid[:, None, None, :] | invalid[:, None, :, None]
        mask = mask.float().masked_fill(mask, float("-inf"))
        position_embeddings = self.rotary_emb(pixel_position_ids)
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_embeddings, mask, pixel_position_ids)
        return hidden_states


class Gemma4VisionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_embedder = Gemma4VisionPatchEmbedder(config)
        self.encoder = Gemma4VisionEncoder(config)
        self.pooler = Gemma4VisionPooler(config)
        if config.standardize:
            self.register_buffer("std_bias", torch.empty(config.hidden_size))
            self.register_buffer("std_scale", torch.empty(config.hidden_size))

    def forward(self, pixel_values, pixel_position_ids):
        pooling_kernel_size = self.config.pooling_kernel_size
        output_length = pixel_values.shape[-2] // (pooling_kernel_size**2)
        padding_positions = (pixel_position_ids == -1).all(dim=-1)
        inputs_embeds = self.patch_embedder(pixel_values, pixel_position_ids, padding_positions)
        hidden_states = self.encoder(inputs_embeds, ~padding_positions, pixel_position_ids)
        hidden_states, pooler_mask = self.pooler(hidden_states, pixel_position_ids, padding_positions, output_length)
        hidden_states = hidden_states[pooler_mask]
        if self.config.standardize:
            hidden_states = (hidden_states - self.std_bias.float()) * self.std_scale.float()
        return hidden_states.to(inputs_embeds.dtype)
