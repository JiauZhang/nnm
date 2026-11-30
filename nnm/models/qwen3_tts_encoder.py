"""Qwen3-TTS-12Hz speech tokenizer encoder path (Mimi SEANet side).

Raw audio -> causal SEANet downsample stack (25 Hz) -> window transformer ->
EMA residual quantizers (1 semantic + 31 acoustic) -> codec indices. Codebook
weights are shared with the decoder's quantizer groups.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nnm.layers.attention import RotarySelfAttention
from nnm.layers.rope import RoPE, rotary_inv_freq
from nnm.layers.vq import EuclideanCodebook
from nnm.pretrained import PretrainedModel


class MimiConv1d(nn.Module):
    """Mimi's causal conv: pads the full (kernel-1) on the left plus the
    extra right padding needed to hit ceil(n_frames) outputs."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, bias=True, pad_mode="constant"):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)
        self.pad_mode = pad_mode
        self.stride = stride
        effective_kernel = (kernel_size - 1) * dilation + 1
        self.padding_total = effective_kernel - stride

    def extra(self, length):
        effective_kernel = self.padding_total + self.stride
        frames = (length - effective_kernel + self.padding_total) / self.stride + 1
        ideal = (math.ceil(frames) - 1) * self.stride + effective_kernel - self.padding_total
        return ideal - length

    def forward(self, hidden):
        hidden = F.pad(hidden, (self.padding_total, self.extra(hidden.shape[-1])), mode=self.pad_mode)
        return self.conv(hidden).contiguous()


class ResnetBlock(nn.Module):
    def __init__(self, dim, dilations, kernel_sizes=(3, 1)):
        super().__init__()
        hidden = dim // 2
        block = []
        for i, (kernel_size, dilation) in enumerate(zip(kernel_sizes, dilations)):
            in_chs = dim if i == 0 else hidden
            out_chs = dim if i == len(kernel_sizes) - 1 else hidden
            block += [nn.ELU(), MimiConv1d(in_chs, out_chs, kernel_size, dilation=dilation)]
        self.block = nn.ModuleList(block)
        self.shortcut = nn.Identity()

    def forward(self, hidden):
        residual = hidden
        for block in self.block:
            hidden = block(hidden)
        return residual + hidden


class EncoderStack(nn.Module):
    """SEANet downsample stack over raw audio [batch, 1, samples] -> [batch, T, hidden]."""

    def __init__(self, config):
        super().__init__()
        model = [MimiConv1d(config.audio_channels, config.num_filters, config.kernel_size)]
        scaling = 1
        for ratio in reversed(config.upsampling_ratios):
            current = scaling * config.num_filters
            model += [ResnetBlock(current, [config.dilation_growth_rate**j, 1]) for j in range(config.num_residual_layers)]
            model += [nn.ELU(), MimiConv1d(current, current * 2, ratio * 2, stride=ratio)]
            scaling *= 2
        model += [nn.ELU(), MimiConv1d(scaling * config.num_filters, config.hidden_size, config.last_kernel_size)]
        self.layers = nn.ModuleList(model)

    def forward(self, audio):
        hidden = audio
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden.transpose(1, 2)


class EncoderAttention(RotarySelfAttention):
    def __init__(self, config):
        super().__init__(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            qkv_bias=config.attention_bias,
            o_bias=config.attention_bias,
            qk_norm=False,
            sliding_window=config.sliding_window,
        )


class Scale(nn.Module):
    def __init__(self, dim, init_value):
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), init_value))

    def forward(self, hidden):
        return self.scale * hidden


class EncoderMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden):
        return self.fc2(F.gelu(self.fc1(hidden)))


class EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = EncoderAttention(config)
        self.mlp = EncoderMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.mlp_layer_scale = Scale(config.hidden_size, config.layer_scale_initial_scale)
        self.self_attn_layer_scale = Scale(config.hidden_size, config.layer_scale_initial_scale)

    def forward(self, hidden, rotary_embeddings):
        hidden = hidden + self.self_attn_layer_scale(
            self.self_attn(self.input_layernorm(hidden), rotary_embeddings=rotary_embeddings)
        )
        hidden = hidden + self.mlp_layer_scale(self.mlp(self.post_attention_layernorm(hidden)))
        return hidden


class EncoderTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.rotary = RoPE(rotary_inv_freq(config.head_dim, config.rope_theta))

    def forward(self, hidden):
        cos, sin = self.rotary(torch.arange(hidden.shape[1], device=hidden.device))
        for layer in self.layers:
            hidden = layer(hidden, (cos, sin))
        return hidden


class QuantizerGroup(nn.Module):
    def __init__(self, in_dim, dim, codebook_size, count):
        super().__init__()
        self.input_proj = nn.Conv1d(in_dim, dim, kernel_size=1, bias=False)
        self.output_proj = nn.Conv1d(dim, in_dim, kernel_size=1, bias=False)
        self.layers = nn.ModuleList([EuclideanCodebook(dim, codebook_size) for _ in range(count)])

    def encode(self, hidden):
        """hidden: [batch, T, in_dim] -> codes [batch, T, count]."""
        residual = self.input_proj(hidden.transpose(1, 2)).transpose(1, 2)
        indices = []
        for codebook in self.layers:
            codes = codebook.encode(residual)
            residual = residual - codebook.decode(codes)
            indices.append(codes)
        return torch.stack(indices, dim=-1)


class EncoderQuantizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.codebook_dim
        self.semantic = QuantizerGroup(config.hidden_size, dim, config.codebook_size, config.num_semantic_quantizers)
        self.acoustic = QuantizerGroup(
            config.hidden_size, dim, config.codebook_size, config.num_quantizers - config.num_semantic_quantizers
        )

    def encode(self, hidden):
        return torch.cat([self.semantic.encode(hidden), self.acoustic.encode(hidden)], dim=-1)


class Qwen3TTSEncoder(PretrainedModel):
    module_name = "qwen3_tts_encoder"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = EncoderStack(config)
        self.encoder_transformer = EncoderTransformer(config)
        self.downsample = MimiConv1d(
            config.hidden_size, config.hidden_size, kernel_size=4, stride=2, bias=False, pad_mode="replicate"
        )
        self.quantizer = EncoderQuantizer(config)

    def encode(self, audio):
        """audio: [batch, samples] float in [-1, 1] -> codes [batch, T, num_quantizers]."""
        hidden = self.encoder(audio.unsqueeze(1))
        hidden = self.encoder_transformer(hidden)
        hidden = self.downsample(hidden.transpose(1, 2)).transpose(1, 2)
        return self.quantizer.encode(hidden)
