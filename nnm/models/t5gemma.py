import math

import torch
from torch import nn

from nnm.layers.attention import RotarySelfAttention
from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE, rotary_inv_freq
from nnm.pretrained import PretrainedModel


class T5GemmaEncoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.self_attn = RotarySelfAttention(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            head_dim=config.head_dim,
            qkv_bias=config.attention_bias,
            o_bias=config.attention_bias,
            causal=False,
            scale=config.query_pre_attn_scalar**-0.5,
            logit_softcap=config.attn_logit_softcapping,
        )
        self.pre_self_attn_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.post_self_attn_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.mlp = GatedMLP(config.hidden_size, config.intermediate_size, activation="gelu_pytorch_tanh")
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)

    def forward(self, hidden, cos, sin, attention_mask=None, window_mask=None):
        if window_mask is not None and self.layer_type == "sliding_attention":
            shape = (
                (*attention_mask.shape[:2], *window_mask.shape) if attention_mask is not None else (1, 1, *window_mask.shape)
            )
            mask = (
                attention_mask.expand(shape)
                if attention_mask is not None
                else torch.zeros(shape, dtype=hidden.dtype, device=hidden.device)
            )
            attention_mask = mask.masked_fill(~window_mask, torch.finfo(hidden.dtype).min)
        residual = hidden
        attended = self.self_attn(
            self.pre_self_attn_layernorm(hidden),
            rotary_embeddings=(cos, sin),
            attn_mask=attention_mask,
        )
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
