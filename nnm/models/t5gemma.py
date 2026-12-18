import math

import torch
from torch import nn

from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE, apply_rope, rotary_inv_freq
from nnm.pretrained import PretrainedModel


class T5GemmaAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.group = self.num_heads // self.num_kv_heads
        self.scaling = config.query_pre_attn_scalar**-0.5
        self.softcap = config.attn_logit_softcapping
        self.layer_type = config.layer_types[layer_idx]
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)

    def forward(self, hidden, cos, sin, attention_mask, window_mask):
        batch, length, _ = hidden.shape
        query = self.q_proj(hidden).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        query = apply_rope(query, cos, sin)
        key = apply_rope(key, cos, sin)
        key = key.repeat_interleave(self.group, dim=1)
        value = value.repeat_interleave(self.group, dim=1)
        scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) * self.scaling
        if self.softcap is not None:
            scores = torch.tanh(scores / self.softcap) * self.softcap
        if attention_mask is not None:
            scores = scores + attention_mask
        if self.layer_type == "sliding_attention" and window_mask is not None:
            scores = scores.masked_fill(~window_mask, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1).to(query.dtype)
        output = torch.matmul(weights, value).transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(output)


class T5GemmaEncoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = T5GemmaAttention(config, layer_idx)
        self.pre_self_attn_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.post_self_attn_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.mlp = GatedMLP(config.hidden_size, config.intermediate_size, activation="gelu_pytorch_tanh")
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)

    def forward(self, hidden, cos, sin, attention_mask, window_mask):
        residual = hidden
        attended = self.self_attn(self.pre_self_attn_layernorm(hidden), cos, sin, attention_mask, window_mask)
        hidden = residual + self.post_self_attn_layernorm(attended)
        return hidden + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(hidden)))


class T5GemmaEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.rotary = RoPE(rotary_inv_freq(self.head_dim, self.rope_theta))
        self.sliding_window = getattr(config, "sliding_window", None)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, getattr(config, "pad_token_id", None))
        self.layers = nn.ModuleList(T5GemmaEncoderLayer(config, index) for index in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        batch, length, _ = inputs_embeds.shape
        hidden = inputs_embeds * math.sqrt(self.hidden_size)
        cos, sin = self.rotary(torch.arange(length, device=hidden.device))
        bias = None
        if attention_mask is not None:
            pads = attention_mask.to(torch.bool)
            bias = torch.zeros(batch, 1, 1, length, dtype=hidden.dtype, device=hidden.device)
            bias = bias.masked_fill(~pads[:, None, None, :], torch.finfo(bias.dtype).min)
        window = None
        if self.sliding_window is not None and length > self.sliding_window:
            positions = torch.arange(length, device=hidden.device)
            window = (positions[:, None] - positions[None, :]).abs() <= self.sliding_window
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, bias, window)
        return self.norm(hidden)


class T5GemmaEncoderModel(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = T5GemmaEncoder(config)

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
        return self.encoder(input_ids, inputs_embeds, attention_mask)

    def load_weights(self, reader, config):
        for key, tensor in reader.tensors():
            if self.has_weight(key):
                self.set_weight(key, tensor)
                continue
            if key.startswith(("model.decoder.", "lm_head.", "decoder.")):
                continue
            target = key[len("model.") :] if key.startswith("model.") else key
            if target == key or not self.has_weight(target):
                continue
            self.set_weight(target, tensor)
