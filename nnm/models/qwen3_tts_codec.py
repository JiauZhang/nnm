"""Qwen3-TTS-12Hz speech tokenizer (Mimi-derived), decode path.

The decoder turns 16 codebook streams (1 semantic + 15 acoustic) back into
24 kHz audio: EMA residual codebooks, a causal conv, a sliding-window
transformer, and a SnakeBeta/ConvNeXt vocoder — all shared nnm blocks.
"""

import torch
from torch import nn

from nnm.layers.activation import SnakeBeta
from nnm.layers.attention import RotarySelfAttention
from nnm.layers.conv import CausalConv1d, CausalConvNeXtBlock, CausalConvTranspose1d
from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE, rotary_inv_freq
from nnm.layers.scale import LayerScale
from nnm.layers.vocoder import VocoderResidualUnit
from nnm.layers.vq import EuclideanCodebook
from nnm.pretrained import PretrainedModel


class CodecQuantizerGroup(nn.Module):
    """One RVQ group: shared in/out projections over stacked EMA codebooks."""

    def __init__(self, dim, codebook_size, count):
        super().__init__()
        self.input_proj = nn.Conv1d(dim * 2, dim, kernel_size=1, bias=False)
        self.output_proj = nn.Conv1d(dim, dim * 2, kernel_size=1, bias=False)
        self.codebooks = nn.ModuleList([EuclideanCodebook(dim, codebook_size) for _ in range(count)])

    def decode(self, codes):
        quantized = None
        for index, codebook in enumerate(self.codebooks):
            embedded = codebook.decode(codes[:, index]).transpose(1, 2)
            projected = self.output_proj(embedded).transpose(1, 2)
            quantized = projected if quantized is None else quantized + projected
        return quantized


class CodecQuantizer(nn.Module):
    """1 semantic + N acoustic EMA codebook groups (Mimi-style split quantizer)."""

    def __init__(self, config):
        super().__init__()
        dim = config.codebook_dim // 2
        self.semantic = CodecQuantizerGroup(dim, config.codebook_size, config.num_semantic_quantizers)
        self.acoustic = CodecQuantizerGroup(dim, config.codebook_size, config.num_quantizers - config.num_semantic_quantizers)

    def decode(self, codes):
        quantized = self.semantic.decode(
            codes[:, : self.semantic.__len__()] if False else codes[:, : len(self.semantic.codebooks)]
        )
        return quantized + self.acoustic.decode(codes[:, len(self.semantic.codebooks) :])


class CodecAttention(RotarySelfAttention):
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


class CodecTransformerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = CodecAttention(config)
        self.feed_forward = GatedMLP(config.hidden_size, config.intermediate_size)
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention_scale = LayerScale(config.hidden_size, config.layer_scale_initial_scale)
        self.mlp_scale = LayerScale(config.hidden_size, config.layer_scale_initial_scale)

    def forward(self, hidden, cos, sin):
        hidden = hidden + self.attention_scale(self.attention(self.attention_norm(hidden), rotary_embeddings=(cos, sin)))
        hidden = hidden + self.mlp_scale(self.feed_forward(self.mlp_norm(hidden)))
        return hidden


class CodecTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_proj = nn.Linear(config.latent_dim, config.hidden_size)
        self.output_proj = nn.Linear(config.hidden_size, config.latent_dim)
        self.layers = nn.ModuleList([CodecTransformerLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary = RoPE(rotary_inv_freq(config.head_dim, config.rope_theta))

    def forward(self, hidden):
        hidden = self.input_proj(hidden)
        cos, sin = self.rotary(torch.arange(hidden.shape[1], device=hidden.device))
        for layer in self.layers:
            hidden = layer(hidden, cos, sin)
        return self.output_proj(self.norm(hidden))


class CodecDecoderBlock(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        in_dim = config.decoder_dim // 2**index
        out_dim = config.decoder_dim // 2 ** (index + 1)
        rate = config.upsample_rates[index]
        self.block = nn.ModuleList(
            [
                SnakeBeta(in_dim),
                CausalConvTranspose1d(in_dim, out_dim, 2 * rate, rate),
                *[VocoderResidualUnit(out_dim, dilation, SnakeBeta) for dilation in (1, 3, 9)],
            ]
        )

    def forward(self, hidden):
        for block in self.block:
            hidden = block(hidden)
        return hidden


class Qwen3TTSCodec(PretrainedModel):
    module_name = "qwen3_tts_codec"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.quantizer = CodecQuantizer(config)
        self.pre_conv = CausalConv1d(config.codebook_dim, config.latent_dim, kernel_size=3)
        self.pre_transformer = CodecTransformer(config)
        self.upsample = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        CausalConvTranspose1d(config.latent_dim, config.latent_dim, factor, factor),
                        CausalConvNeXtBlock(config.latent_dim),
                    ]
                )
                for factor in config.upsampling_ratios
            ]
        )

        output_dim = config.decoder_dim // 2 ** len(config.upsample_rates)
        decoder = [CausalConv1d(config.latent_dim, config.decoder_dim, kernel_size=7)]
        decoder += [CodecDecoderBlock(config, i) for i in range(len(config.upsample_rates))]
        decoder += [SnakeBeta(output_dim), CausalConv1d(output_dim, 1, kernel_size=7)]
        self.decoder = nn.ModuleList(decoder)

    def decode(self, codes):
        """codes: [batch, num_quantizers, frames] -> audio [batch, 1, samples]."""
        hidden = self.quantizer.decode(codes).transpose(1, 2)
        hidden = self.pre_conv(hidden).transpose(1, 2)
        hidden = self.pre_transformer(hidden).permute(0, 2, 1)
        for blocks in self.upsample:
            for block in blocks:
                hidden = block(hidden)
        wav = hidden
        for block in self.decoder:
            wav = block(wav)
        return wav.clamp(min=-1, max=1)
