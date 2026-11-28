import math
from functools import partial

import torch
from torch import nn

from nnm.layers.activation import SnakeBeta
from nnm.layers.attention import RotarySelfAttention
from nnm.layers.conv import CausalConv1d, CausalConvNeXtBlock, CausalConvTranspose1d
from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE, rotary_inv_freq
from nnm.layers.transformer import RotaryLayerScaleBlock
from nnm.layers.vocoder import VocoderUpsampleBlock
from nnm.layers.vq import ResidualVectorQuantization, VectorQuantizer
from nnm.pretrained import PretrainedModel


class CodecAttention(RotarySelfAttention):
    def __init__(self, config):
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        super().__init__(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            head_dim,
            qkv_bias=config.attention_bias,
            o_bias=config.attention_bias,
            sliding_window=config.sliding_window,
        )


class CodecTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.input_proj = nn.Linear(config.latent_dim, config.hidden_size)
        self.output_proj = nn.Linear(config.hidden_size, config.latent_dim)
        self.layers = nn.ModuleList(
            [
                RotaryLayerScaleBlock(
                    config.hidden_size,
                    CodecAttention(config),
                    GatedMLP(config.hidden_size, config.intermediate_size),
                    norm_layer=partial(RMSNorm, eps=config.rms_norm_eps),
                    layerscale_init=config.layer_scale_initial_scale,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.rotary_emb = RoPE(rotary_inv_freq(head_dim, config.rope_theta))

    def forward(self, hidden):
        hidden = self.input_proj(hidden)
        positions = torch.arange(0, hidden.shape[1], device=hidden.device)
        rotary_embeddings = self.rotary_emb(positions)
        for layer in self.layers:
            hidden = layer(hidden, rotary_embeddings)
        return self.output_proj(self.norm(hidden))


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, dimension, input_dimension, output_dimension, n_q, bins):
        super().__init__()
        self.input_proj = nn.Conv1d(input_dimension, dimension, 1, bias=False)
        self.output_proj = nn.Conv1d(dimension, output_dimension, 1, bias=False)
        self.vq = ResidualVectorQuantization([VectorQuantizer(dim=dimension, codebook_size=bins) for _ in range(n_q)])

    def decode(self, codes):
        return self.output_proj(self.vq.decode(codes))


class SplitResidualVectorQuantizer(nn.Module):
    def __init__(self, dimension, num_quantizers, codebook_size, input_dimension, output_dimension):
        super().__init__()
        self.n_q_semantic = 1
        self.rvq_first = ResidualVectorQuantizer(dimension, input_dimension, output_dimension, 1, codebook_size)
        self.rvq_rest = ResidualVectorQuantizer(dimension, input_dimension, output_dimension, num_quantizers - 1, codebook_size)

    def decode(self, codes):
        quantized = self.rvq_first.decode(codes[:, : self.n_q_semantic])
        if codes.shape[1] > self.n_q_semantic:
            quantized = quantized + self.rvq_rest.decode(codes[:, self.n_q_semantic :])
        return quantized


class CodecDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.total_upsample = math.prod(config.upsample_rates + config.upsampling_ratios)
        self.pre_transformer = CodecTransformer(config)
        self.quantizer = SplitResidualVectorQuantizer(
            dimension=config.codebook_dim // 2,
            num_quantizers=config.num_quantizers,
            codebook_size=config.codebook_size,
            input_dimension=config.codebook_dim,
            output_dimension=config.codebook_dim,
        )
        self.pre_conv = CausalConv1d(config.codebook_dim, config.latent_dim, kernel_size=3)
        upsample = []
        for factor in config.upsampling_ratios:
            upsample.append(
                nn.ModuleList(
                    [
                        CausalConvTranspose1d(config.latent_dim, config.latent_dim, factor, factor),
                        CausalConvNeXtBlock(config.latent_dim),
                    ]
                )
            )
        self.upsample = nn.ModuleList(upsample)

        decoder = [CausalConv1d(config.latent_dim, config.decoder_dim, 7)]
        for index in range(len(config.upsample_rates)):
            decoder.append(
                VocoderUpsampleBlock(
                    config.decoder_dim // 2**index,
                    config.decoder_dim // 2 ** (index + 1),
                    config.upsample_rates[index],
                    SnakeBeta,
                )
            )
        output_dim = config.decoder_dim // 2 ** len(config.upsample_rates)
        decoder += [SnakeBeta(output_dim), CausalConv1d(output_dim, 1, 7)]
        self.decoder = nn.ModuleList(decoder)

    def forward(self, codes):
        hidden = self.quantizer.decode(codes)
        hidden = self.pre_conv(hidden).transpose(1, 2)
        hidden = self.pre_transformer(hidden)
        hidden = hidden.permute(0, 2, 1)
        for blocks in self.upsample:
            for block in blocks:
                hidden = block(hidden)
        for block in self.decoder:
            hidden = block(hidden)
        return hidden.clamp(min=-1, max=1)


class Qwen3TTSCodec(PretrainedModel):
    module_name = "codec"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.decoder = CodecDecoder(config.decoder_config)

    def decode(self, codes):
        if codes.dim() == 2:
            codes = codes.transpose(0, 1).unsqueeze(0)
        if codes.shape[1] != self.config.decoder_config.num_quantizers:
            raise ValueError(f"Expected {self.config.decoder_config.num_quantizers} codebooks, got {codes.shape[1]}")
        return self.decoder(codes)
