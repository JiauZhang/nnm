import math

import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.activation import get_activation
from nnm.layers.norm import RMSNorm
from nnm.models.gemma4.common import Gemma4ClippableLinear


class Gemma4AudioRelPositionalEncoding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.context_size = config.attention_chunk_size + config.attention_context_left - 1 + config.attention_context_right
        min_timescale = 1.0
        max_timescale = 10000.0
        num_timescales = self.hidden_size // 2
        increment = math.log(max_timescale / min_timescale) / max(num_timescales - 1, 1)
        inv_timescales = min_timescale * torch.exp(torch.arange(num_timescales) * -increment)
        self.register_buffer("inv_timescales", inv_timescales.unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, hidden_states):
        positions = torch.arange(self.context_size // 2, -1, -1, device=hidden_states.device)[:, None]
        scaled = positions * self.inv_timescales.to(device=hidden_states.device)
        return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).to(dtype=hidden_states.dtype)


class Gemma4AudioAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads
        self.q_scale = (self.head_dim**-0.5) / math.log(2)
        self.k_scale = math.log(1 + math.e) / math.log(2)
        self.chunk_size = config.attention_chunk_size
        self.max_past_horizon = config.attention_context_left - 1
        self.max_future_horizon = config.attention_context_right
        self.context_size = self.chunk_size + self.max_past_horizon + self.max_future_horizon

        self.q_proj = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size)
        self.k_proj = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size)
        self.v_proj = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size)
        self.post = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size)
        self.relative_k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.per_dim_scale = nn.Parameter(torch.zeros(self.head_dim))
        self.register_buffer("softcap", torch.tensor(config.attention_logit_cap), persistent=False)

    def _convert_to_block(self, hidden_states):
        batch_size, seq_len, num_heads, head_dim = hidden_states.shape
        num_blocks = (seq_len + self.chunk_size - 1) // self.chunk_size
        pad = num_blocks * self.chunk_size - seq_len
        hidden_states = F.pad(hidden_states, (0, 0, 0, 0, 0, pad))
        return hidden_states.reshape(batch_size, num_blocks, self.chunk_size, num_heads, head_dim).contiguous()

    def _extract_block_context(self, hidden_states):
        batch_size, seq_len, num_heads, head_dim = hidden_states.shape
        hidden_states = F.pad(
            hidden_states,
            (0, 0, 0, 0, self.max_past_horizon, self.max_future_horizon + self.chunk_size - 1),
        )
        hidden_states = hidden_states.unfold(1, self.context_size, self.chunk_size)
        return torch.movedim(hidden_states, -1, 2).contiguous()

    def _rel_shift(self, x):
        batch_size, num_heads, num_blocks, block_size, position_length = x.shape
        context_size = self.context_size
        x = F.pad(x, (0, context_size + 1 - position_length))
        x = x.view(batch_size, num_heads, num_blocks, block_size * (context_size + 1))
        x = x[..., : block_size * context_size]
        return x.view(batch_size, num_heads, num_blocks, block_size, context_size)

    def forward(self, hidden_states, position_embeddings, attention_mask=None):
        batch_size, seq_length, _ = hidden_states.shape
        shape = (batch_size, seq_length, self.num_heads, self.head_dim)

        query_states = self.q_proj(hidden_states).float().view(shape)
        key_states = self.k_proj(hidden_states).float().view(shape)
        value_states = self.v_proj(hidden_states).float().view(shape)

        query_states = query_states * self.q_scale * F.softplus(self.per_dim_scale)
        key_states = key_states * self.k_scale

        query_states = self._convert_to_block(query_states)
        key_states = self._extract_block_context(key_states)
        value_states = self._extract_block_context(value_states)
        num_blocks = query_states.shape[1]

        relative_key = self.relative_k_proj(position_embeddings).view(-1, self.num_heads, self.head_dim)
        queries = query_states.permute(0, 3, 1, 2, 4)
        matrix_ac = queries @ key_states.permute(0, 3, 1, 4, 2)
        matrix_bd = queries.reshape(batch_size, self.num_heads, -1, self.head_dim) @ relative_key.permute(1, 2, 0)
        matrix_bd = self._rel_shift(matrix_bd.reshape(batch_size, self.num_heads, num_blocks, self.chunk_size, -1))

        attn_weights = torch.tanh((matrix_ac + matrix_bd) / self.softcap) * self.softcap
        if attention_mask is not None:
            attn_weights = attn_weights.masked_fill(attention_mask != 0, self.config.attention_invalid_logits_value)
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(value_states.dtype)
        attn_output = attn_weights @ value_states.permute(0, 3, 1, 2, 4)
        attn_output = attn_output.permute(0, 2, 3, 1, 4).reshape(batch_size, num_blocks * self.chunk_size, -1)
        return self.post(attn_output[:, :seq_length].contiguous().to(hidden_states.dtype))


class Gemma4AudioSubSampleConvProjectionLayer(nn.Module):
    def __init__(self, in_channels, out_channels, norm_eps):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(2, 2), padding=1, bias=False)
        self.norm = nn.LayerNorm(out_channels, eps=norm_eps, elementwise_affine=True, bias=False)
        self.act = nn.ReLU()

    def forward(self, hidden_states, mask=None):
        if mask is not None:
            hidden_states = hidden_states * mask.to(device=hidden_states.device)[:, None, :, None]
        hidden_states = self.conv(hidden_states.to(self.conv.weight.dtype))
        hidden_states = self.act(self.norm(hidden_states.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous())
        if mask is not None:
            mask = mask[:, ::2]
        return hidden_states, mask


class Gemma4AudioSubSampleConvProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = config.subsampling_conv_channels
        self.layer0 = Gemma4AudioSubSampleConvProjectionLayer(1, channels[0], config.rms_norm_eps)
        self.layer1 = Gemma4AudioSubSampleConvProjectionLayer(channels[0], channels[1], config.rms_norm_eps)
        self.input_proj_linear = nn.Linear((channels[0] // 4) * channels[1], config.hidden_size, bias=False)

    def forward(self, input_features, input_features_mask=None):
        hidden_states, mask = self.layer0(input_features.unsqueeze(1), input_features_mask)
        hidden_states, mask = self.layer1(hidden_states, mask)
        batch_size, _, seq_len, _ = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 3, 1).contiguous().reshape(batch_size, seq_len, -1)
        return self.input_proj_linear(hidden_states), mask


class Gemma4AudioFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ffw_layer_1 = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size * 4)
        self.ffw_layer_2 = Gemma4ClippableLinear(config, config.hidden_size * 4, config.hidden_size)
        self.pre_layer_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_layer_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.act_fn = get_activation(config.hidden_act)
        self.gradient_clipping = config.gradient_clipping
        self.post_layer_scale = config.residual_weight

    def forward(self, hidden_states):
        gradient_clipping = min(self.gradient_clipping, torch.finfo(hidden_states.dtype).max)
        residual = hidden_states
        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.pre_layer_norm(hidden_states)
        hidden_states = self.act_fn(self.ffw_layer_1(hidden_states))
        hidden_states = torch.clamp(self.ffw_layer_2(hidden_states), -gradient_clipping, gradient_clipping)
        return residual + self.post_layer_norm(hidden_states) * self.post_layer_scale


class Gemma4AudioCausalConv1d(nn.Conv1d):
    @property
    def left_pad(self):
        return (self.kernel_size[0] - 1) * self.dilation[0] + 1 - self.stride[0]

    def forward(self, x):
        return super().forward(F.pad(x, (self.left_pad, 0)))


class Gemma4AudioLightConv1d(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_start = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size * 2)
        self.linear_end = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size)
        self.depthwise_conv1d = Gemma4AudioCausalConv1d(
            config.hidden_size,
            config.hidden_size,
            kernel_size=config.conv_kernel_size,
            groups=config.hidden_size,
            bias=False,
        )
        self.pre_layer_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.conv_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.act_fn = get_activation(config.hidden_act)
        self.gradient_clipping = config.gradient_clipping

    def forward(self, hidden_states):
        residual = hidden_states
        hidden_states = F.glu(self.linear_start(self.pre_layer_norm(hidden_states)), dim=-1)
        hidden_states = self.depthwise_conv1d(hidden_states.transpose(1, 2)).transpose(1, 2)
        clipping = min(self.gradient_clipping, torch.finfo(hidden_states.dtype).max)
        hidden_states = torch.clamp(hidden_states, -clipping, clipping)
        return residual + self.linear_end(self.act_fn(self.conv_norm(hidden_states)))


class Gemma4AudioLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.feed_forward1 = Gemma4AudioFeedForward(config)
        self.feed_forward2 = Gemma4AudioFeedForward(config)
        self.self_attn = Gemma4AudioAttention(config, layer_idx)
        self.lconv1d = Gemma4AudioLightConv1d(config)
        eps = config.rms_norm_eps
        self.norm_pre_attn = RMSNorm(config.hidden_size, eps=eps)
        self.norm_post_attn = RMSNorm(config.hidden_size, eps=eps)
        self.norm_out = RMSNorm(config.hidden_size, eps=eps)
        self.gradient_clipping = config.gradient_clipping

    def forward(self, hidden_states, attention_mask, position_embeddings):
        clipping = min(self.gradient_clipping, torch.finfo(self.norm_pre_attn.weight.dtype).max)
        hidden_states = self.feed_forward1(hidden_states)
        residual = hidden_states
        hidden_states = self.norm_pre_attn(torch.clamp(hidden_states, -clipping, clipping))
        hidden_states = self.norm_post_attn(
            torch.clamp(self.self_attn(hidden_states, position_embeddings, attention_mask), -clipping, clipping)
        )
        hidden_states = residual + hidden_states
        hidden_states = self.lconv1d(hidden_states)
        hidden_states = self.feed_forward2(hidden_states)
        return self.norm_out(torch.clamp(hidden_states, -clipping, clipping))


class Gemma4AudioModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.subsample_conv_projection = Gemma4AudioSubSampleConvProjection(config)
        self.rel_pos_enc = Gemma4AudioRelPositionalEncoding(config)
        self.layers = nn.ModuleList([Gemma4AudioLayer(config, i) for i in range(config.num_hidden_layers)])
        self.output_proj = nn.Linear(config.hidden_size, config.output_proj_dims, bias=True)

    def _blocked_mask(self, valid_mask):
        batch_size, seq_len = valid_mask.shape
        chunk_size = self.config.attention_chunk_size
        left = self.config.attention_context_left - 1
        right = self.config.attention_context_right

        row = torch.arange(seq_len, device=valid_mask.device)[:, None]
        col = torch.arange(seq_len, device=valid_mask.device)[None, :]
        dist = row - col
        window = ((dist >= 0) & (dist < left)) | ((dist < 0) & (-dist < right))
        invalid = (~window)[None, None] | (~valid_mask[:, None, None, :]) | (~valid_mask[:, None, :, None])

        num_blocks = (seq_len + chunk_size - 1) // chunk_size
        pad = num_blocks * chunk_size - seq_len
        mask_4d = F.pad(invalid.float(), (0, pad, 0, pad), value=1.0)
        mask_5d = mask_4d.reshape(batch_size, 1, num_blocks, chunk_size, num_blocks * chunk_size)
        mask_5d = F.pad(mask_5d, (left, right), value=1.0)

        block_starts = torch.arange(num_blocks, device=valid_mask.device) * chunk_size
        offsets = torch.arange(chunk_size + left + right, device=valid_mask.device)
        kv_indices = block_starts[:, None] + offsets[None, :]
        kv_indices = kv_indices[None, None, :, None, :].expand(batch_size, 1, -1, chunk_size, -1)
        return mask_5d.gather(-1, kv_indices)[:, 0]

    def forward(self, input_features, attention_mask=None):
        hidden_states, output_mask = self.subsample_conv_projection(input_features, attention_mask)
        position_embeddings = self.rel_pos_enc(hidden_states)
        blocked_mask = self._blocked_mask(output_mask.bool()) if output_mask is not None else None
        for layer in self.layers:
            hidden_states = layer(hidden_states, blocked_mask, position_embeddings)
        return self.output_proj(hidden_states), output_mask
