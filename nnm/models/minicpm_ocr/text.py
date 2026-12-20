import torch
import torch.nn.functional as F
from functools import partial
from torch import nn

from nnm.layers.attention import RotarySelfAttention
from nnm.layers.delta_rule import delta_chunked, delta_recurrent, l2norm
from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNormGated, ZCRMSNorm
from nnm.layers.rope import RoPE, rotary_inv_freq


class GatedDeltaNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_value_heads = config.linear_num_value_heads
        self.num_key_heads = config.linear_num_key_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.key_dim = self.key_head_dim * self.num_key_heads
        self.value_dim = self.value_head_dim * self.num_value_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=self.conv_kernel_size, groups=self.conv_dim, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_value_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_value_heads))
        self.norm = RMSNormGated(self.value_head_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_value_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_value_heads, bias=False)

    def forward(self, x, cache=None):
        batch, seq_len = x.shape[:2]
        mixed_qkv = self.in_proj_qkv(x).transpose(1, 2)
        z = self.in_proj_z(x).view(batch, seq_len, -1, self.value_head_dim)
        beta_input = self.in_proj_b(x)
        alpha_input = self.in_proj_a(x)

        if cache is None:
            combined = F.pad(mixed_qkv, (self.conv_kernel_size - 1, 0))
        else:
            combined = cache.update_conv(mixed_qkv)
        mixed_qkv = F.conv1d(combined, self.conv.weight, None, groups=self.conv_dim)[..., -seq_len:]
        mixed_qkv = F.silu(mixed_qkv).transpose(1, 2)

        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch, seq_len, -1, self.key_head_dim)
        key = key.reshape(batch, seq_len, -1, self.key_head_dim)
        value = value.reshape(batch, seq_len, -1, self.value_head_dim)

        ratio = self.num_value_heads // self.num_key_heads
        if ratio > 1:
            query = query.repeat_interleave(ratio, dim=2)
            key = key.repeat_interleave(ratio, dim=2)

        query = l2norm(query) * (self.key_head_dim**-0.5)
        key = l2norm(key)
        beta = beta_input.sigmoid()
        decay = (-self.A_log.float().exp() * F.softplus(alpha_input.float() + self.dt_bias)).exp()
        initial_state = cache.recurrent_state if cache is not None else None

        if cache is not None and initial_state is not None and seq_len == 1:
            output, state = delta_recurrent(query, key, value, beta, decay, state=initial_state)
        else:
            output, state = delta_chunked(query, key, value, beta, decay, chunk_size=64, state=initial_state)
        if cache is not None:
            cache.update_recurrent(state)

        output = output.to(x.dtype).reshape(-1, self.value_head_dim)
        output = self.norm(output, z.reshape(-1, self.value_head_dim))
        return self.out_proj(output.reshape(batch, seq_len, -1))


class TextAttention(RotarySelfAttention):
    def __init__(self, config):
        super().__init__(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            qkv_bias=config.attention_bias,
            o_bias=config.attention_bias,
            qk_norm=True,
            norm_layer=partial(ZCRMSNorm, eps=config.rms_norm_eps),
        )
        self.q_proj = nn.Linear(
            config.hidden_size,
            2 * config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )

    def forward(self, x, rotary_embeddings=None, cache=None, attn_mask=None):
        batch, seq_len = x.shape[:2]
        query, key, value = self.project(x)
        query = query.view(batch, seq_len, self.num_heads, 2 * self.head_dim)
        query, gate = query.chunk(2, dim=-1)
        gate = gate.reshape(batch, seq_len, -1)
        query = query.reshape(batch, seq_len, -1)
        query, key, value = self.split_heads(query, key, value)
        query, key = self.apply_rotary(query, key, rotary_embeddings)
        output = self.attend_heads(query, key, value, cache=cache, attn_mask=attn_mask)
        return self.o_proj(output * torch.sigmoid(gate))


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_index):
        super().__init__()
        self.layer_type = config.layer_types[layer_index]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config)
        else:
            self.attn = TextAttention(config)
        self.mlp = GatedMLP(config.hidden_size, config.intermediate_size)
        self.norm_1 = ZCRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm_2 = ZCRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, cos, sin, cache=None):
        residual = x
        hidden = self.norm_1(x)
        if self.layer_type == "linear_attention":
            hidden = self.linear_attn(hidden, cache=cache)
        else:
            hidden = self.attn(hidden, rotary_embeddings=(cos, sin), cache=cache)
        x = residual + hidden

        residual = x
        hidden = self.mlp(self.norm_2(x))
        return residual + hidden


class Qwen3_5Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer_types = config.layer_types
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=getattr(config, "pad_token_id", None)
        )
        self.layers = nn.ModuleList([DecoderLayer(config, layer_index) for layer_index in range(config.num_hidden_layers)])
        self.norm = ZCRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rope = RoPE(
            rotary_inv_freq(
                config.head_dim,
                config.rope_parameters["rope_theta"],
                int(config.head_dim * config.rope_parameters.get("partial_rotary_factor", 1.0)),
            )
        )

    def forward(self, input_ids=None, inputs_embeds=None, position_ids=None, cache=None):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        seq_len = inputs_embeds.shape[1]

        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(start, start + seq_len, device=inputs_embeds.device)
        cos, sin = self.rope(position_ids.view(1, -1))

        layers = cache.layers if cache is not None else [None] * len(self.layers)
        for layer, layer_cache in zip(self.layers, layers):
            inputs_embeds = layer(inputs_embeds, cos, sin, cache=layer_cache)

        return self.norm(inputs_embeds)
