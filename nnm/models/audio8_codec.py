import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.activation import Snake
from nnm.layers.attention import InterleavedRotarySelfAttention
from nnm.layers.conv import CausalConv1d, CausalConvNeXtBlock, CausalConvTranspose1d
from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import rotary_inv_freq
from nnm.layers.scale import LayerScale
from nnm.layers.vocoder import VocoderResidualUnit, VocoderUpsampleBlock
from nnm.layers.vq import EmbeddingCodebook, ResidualVectorQuantization
from nnm.pretrained import PretrainedModel


class CodecTransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = InterleavedRotarySelfAttention(
            config.dim, config.n_head, config.n_local_heads, config.head_dim, causal=True
        )
        self.feed_forward = GatedMLP(config.dim, config.intermediate_size)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attention_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attention_layer_scale = LayerScale(config.dim, 1e-2)
        self.ffn_layer_scale = LayerScale(config.dim, 1e-2)

    def forward(self, hidden, rotary_embeddings, mask):
        hidden = hidden + self.attention_layer_scale(
            self.attention(self.attention_norm(hidden), rotary_embeddings=rotary_embeddings, attn_mask=mask)
        )
        return hidden + self.ffn_layer_scale(self.feed_forward(self.ffn_norm(hidden)))


class WindowTransformer(nn.Module):
    def __init__(self, config, input_dim, window_size, causal=True):
        super().__init__()
        self.layers = nn.ModuleList([CodecTransformerBlock(config) for _ in range(config.n_layer)])
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.window_size = window_size
        self.causal = causal
        self.channels_first = config.channels_first
        self.input_proj = nn.Linear(input_dim, config.dim) if input_dim != config.dim else nn.Identity()
        self.output_proj = nn.Linear(config.dim, input_dim) if input_dim != config.dim else nn.Identity()
        self.look_ahead_conv = nn.Identity()
        self.register_buffer("inv_freq", rotary_inv_freq(config.head_dim, config.rope_base), persistent=False)
        self.input_dim = input_dim
        self.output_dim = input_dim

    def forward(self, hidden, lengths=None):
        if self.channels_first:
            hidden = hidden.transpose(1, 2)
        hidden = self.look_ahead_conv(self.input_proj(hidden))
        length = hidden.shape[1]
        row = torch.arange(length, device=hidden.device)[:, None]
        column = torch.arange(length, device=hidden.device)[None, :]
        mask = column <= row
        if self.window_size is not None:
            mask = mask & (column >= (row - self.window_size + 1).clamp_min(0))
        mask = mask[None, None]
        angles = torch.arange(length, device=hidden.device)[:, None].float() * self.inv_freq
        cos = angles.cos().to(torch.bfloat16).float().repeat_interleave(2, dim=-1)
        sin = angles.sin().to(torch.bfloat16).float().repeat_interleave(2, dim=-1)
        rotary_embeddings = (cos, sin)
        for layer in self.layers:
            hidden = layer(hidden, rotary_embeddings, mask)
        hidden = self.output_proj(self.norm(hidden))
        return hidden.transpose(1, 2) if self.channels_first else hidden


class CodecVectorQuantizer(nn.Module):
    def __init__(self, input_dim, codebook_size, codebook_dim):
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.in_proj = torch.nn.utils.weight_norm(nn.Conv1d(input_dim, codebook_dim, kernel_size=1))
        self.out_proj = torch.nn.utils.weight_norm(nn.Conv1d(codebook_dim, input_dim, kernel_size=1))
        self.codebook = EmbeddingCodebook(codebook_dim, codebook_size, normalize=True)

    def decode(self, codes):
        return self.out_proj(self.codebook.decode(codes).transpose(1, 2))

    def encode(self, hidden):
        batch, _, length = hidden.shape
        flat = hidden.transpose(1, 2).reshape(batch * length, -1)
        return self.codebook.encode(flat).view(batch, length)

    def quantize(self, hidden):
        projected = self.in_proj(hidden)
        indices = self.encode(projected)
        quantized = self.codebook.decode(indices).transpose(1, 2)
        straight = projected + (quantized - projected).detach()
        return self.out_proj(straight), indices


class CodecDownsampleQuantizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.semantic_quantizer = ResidualVectorQuantization([CodecVectorQuantizer(1024, 4096, 8)])
        self.quantizer = ResidualVectorQuantization([CodecVectorQuantizer(1024, 1024, 8) for _ in range(9)])
        convnext = partial(CausalConvNeXtBlock, 1024)
        self.downsample = nn.Sequential(
            nn.Sequential(CausalConv1d(1024, 1024, kernel_size=2, stride=2), convnext()),
            nn.Sequential(CausalConv1d(1024, 1024, kernel_size=2, stride=2), convnext()),
        )
        self.upsample = nn.Sequential(
            nn.Sequential(CausalConvTranspose1d(1024, 1024, kernel_size=2, stride=2), convnext()),
            nn.Sequential(CausalConvTranspose1d(1024, 1024, kernel_size=2, stride=2), convnext()),
        )
        pre = CodecTransformerConfig(n_layer=8, n_head=16, dim=1024, intermediate_size=3072)
        post = CodecTransformerConfig(
            n_layer=config.codec_post_n_layer,
            n_head=config.codec_post_n_head,
            n_local_heads=config.codec_post_n_local_heads,
            dim=1024,
            intermediate_size=config.codec_post_intermediate_size,
        )
        self.pre_module = WindowTransformer(pre, 1024, window_size=128)
        self.post_module = WindowTransformer(post, 1024, window_size=128)
        self.semantic_predictor_module = nn.Identity()

    def forward(self, hidden):
        length = hidden.shape[-1]
        hidden = self.pre_module(self.downsample(hidden))
        semantic, semantic_codes = self.semantic_quantizer.encode(hidden)
        residual, residual_codes = self.quantizer.encode(hidden - semantic)
        hidden = self.upsample(self.post_module(semantic + residual))
        difference = length - hidden.shape[-1]
        if difference > 0:
            hidden = F.pad(hidden, (difference, 0))
        elif difference < 0:
            hidden = hidden[..., -difference:]
        return hidden, torch.cat((semantic_codes, residual_codes), dim=1)

    def decode(self, codes):
        codes = codes.clone()
        codes[:, 0].clamp_(0, self.semantic_quantizer.codebook_size - 1)
        codes[:, 1:].clamp_(0, self.quantizer.codebook_size - 1)
        semantic = self.semantic_quantizer.decode(codes[:, :1])
        residual = self.quantizer.decode(codes[:, 1:])
        return self.upsample(self.post_module(semantic + residual))


class CodecEncoderBlock(nn.Module):
    def __init__(self, dim, stride, transformer_layers):
        super().__init__()
        modules = [
            VocoderResidualUnit(dim // 2, 1, Snake, weight_norm=True),
            VocoderResidualUnit(dim // 2, 3, Snake, weight_norm=True),
            VocoderResidualUnit(dim // 2, 9, Snake, weight_norm=True),
            Snake(dim // 2),
            CausalConv1d(dim // 2, dim, kernel_size=2 * stride, stride=stride).apply_weight_norm(),
        ]
        if transformer_layers:
            config = CodecTransformerConfig(n_layer=transformer_layers, n_head=dim // 64, dim=dim, intermediate_size=dim * 3)
            modules.append(WindowTransformer(config, dim, window_size=512))
        else:
            modules.append(nn.Identity())
        self.block = nn.Sequential(*modules)

    def forward(self, hidden):
        return self.block(hidden)


class CodecEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        dim = 64
        modules = [CausalConv1d(1, dim, kernel_size=7).apply_weight_norm()]
        for stride, transformer_layers in zip((2, 4, 8, 8), (0, 0, 0, 4)):
            dim *= 2
            modules.append(CodecEncoderBlock(dim, stride, transformer_layers))
        modules.extend((Snake(dim), CausalConv1d(dim, 1024, kernel_size=3).apply_weight_norm()))
        self.block = nn.Sequential(*modules)

    def forward(self, hidden):
        return self.block(hidden)


class CodecDecoder(nn.Module):
    def __init__(self, channels=1536, rates=(8, 8, 4, 2)):
        super().__init__()
        modules = [CausalConv1d(1024, channels, kernel_size=7).apply_weight_norm()]
        for index, stride in enumerate(rates):
            modules.append(
                VocoderUpsampleBlock(channels // 2**index, channels // 2 ** (index + 1), stride, Snake, weight_norm=True)
            )
        modules.extend(
            (
                Snake(channels // 2 ** len(rates)),
                CausalConv1d(channels // 2 ** len(rates), 1, kernel_size=7).apply_weight_norm(),
                nn.Tanh(),
            )
        )
        self.model = nn.Sequential(*modules)

    def forward(self, hidden):
        return self.model(hidden)


class CodecTransformerConfig:
    def __init__(
        self,
        n_layer,
        n_head,
        dim,
        intermediate_size,
        n_local_heads=-1,
        head_dim=64,
        rope_base=10000.0,
        norm_eps=1e-5,
        dropout_rate=0.1,
        attn_dropout_rate=0.1,
        channels_first=True,
    ):
        self.n_layer = n_layer
        self.n_head = n_head
        self.dim = dim
        self.intermediate_size = intermediate_size
        self.n_local_heads = n_head if n_local_heads == -1 else n_local_heads
        self.head_dim = head_dim
        self.rope_base = rope_base
        self.norm_eps = norm_eps
        self.dropout_rate = dropout_rate
        self.attn_dropout_rate = attn_dropout_rate
        self.channels_first = channels_first


class Audio8Codec(PretrainedModel):
    module_name = "audio8_codec"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = CodecEncoder()
        self.quantizer = CodecDownsampleQuantizer(config)
        self.decoder = CodecDecoder()

    def decode(self, codes):
        return self.decoder(self.quantizer.decode(codes.long()))

    def encode(self, audio, lengths=None):
        padded = F.pad(audio, (0, math.ceil(audio.shape[-1] / 2048) * 2048 - audio.shape[-1]))
        return self.quantizer(self.encoder(padded))[1]
