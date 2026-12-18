import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.activation import get_activation
from nnm.layers.attention import SelfAttention
from nnm.layers.conv import ConvNormAct
from nnm.layers.mlp import MLP


class EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.encoder_hidden_dim
        self.normalize_before = config.normalize_before
        self.dropout = config.dropout
        self.self_attn = SelfAttention(hidden, config.encoder_attention_heads, qkv_bias=True, o_bias=True, causal=False)
        self.self_attn_layer_norm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)
        self.mlp = MLP(hidden, config.encoder_ffn_dim, activation=config.encoder_activation_function)
        self.final_layer_norm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)

    def forward(self, hidden, pos_embed=None):
        residual = hidden
        if self.normalize_before:
            hidden = self.self_attn_layer_norm(hidden)
        hidden = F.dropout(self.self_attn(hidden, qk_pos=pos_embed), p=self.dropout, training=self.training)
        hidden = residual + hidden
        if self.normalize_before:
            hidden = self.final_layer_norm(hidden)
        else:
            hidden = self.self_attn_layer_norm(hidden)
        residual = hidden
        hidden = residual + self.mlp(hidden)
        return hidden if self.normalize_before else self.final_layer_norm(hidden)


class AIFI(nn.Module):
    def __init__(self, config, position_embed=None):
        super().__init__()
        self.hidden_size = config.encoder_hidden_dim
        self.position_embed = position_embed
        self.layers = nn.ModuleList([EncoderLayer(config) for _ in range(config.encoder_layers)])

    def forward(self, hidden):
        batch, channels, height, width = hidden.shape
        hidden = hidden.flatten(2).transpose(1, 2)
        pos_embed = None if self.position_embed is None else self.position_embed(hidden, height, width)
        for layer in self.layers:
            hidden = layer(hidden, pos_embed)
        return hidden.transpose(1, 2).reshape(batch, channels, height, width).contiguous()


class RepVGGBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = int(config.encoder_hidden_dim * config.hidden_expansion)
        self.spatial_conv = ConvNormAct(channels, channels, 3, activation=None, padding=1)
        self.channel_conv = ConvNormAct(channels, channels, 1, activation=None, padding=0)
        self.activation = get_activation(config.activation_function)

    def forward(self, hidden):
        return self.activation(self.spatial_conv(hidden) + self.channel_conv(hidden))


class CSPRepLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        in_channels = config.encoder_hidden_dim * 2
        out_channels = config.encoder_hidden_dim
        hidden = int(out_channels * config.hidden_expansion)
        activation = config.activation_function
        self.input_conv = ConvNormAct(in_channels, hidden, 1, padding=0, activation=activation)
        self.shortcut_conv = ConvNormAct(in_channels, hidden, 1, padding=0, activation=activation)
        self.bottlenecks = nn.Sequential(*[RepVGGBlock(config) for _ in range(3)])
        self.output_conv = (
            ConvNormAct(hidden, out_channels, 1, padding=0, activation=activation) if hidden != out_channels else None
        )

    def forward(self, hidden):
        hidden = self.bottlenecks(self.input_conv(hidden)) + self.shortcut_conv(hidden)
        return hidden if self.output_conv is None else self.output_conv(hidden)


class HybridEncoder(nn.Module):
    def __init__(self, config, in_channels, position_embed=None):
        super().__init__()
        channels = config.encoder_hidden_dim
        self.num_levels = len(in_channels)
        self.encode_proj_layers = config.encode_proj_layers
        self.aifi = nn.ModuleList([AIFI(config, position_embed) for _ in config.encode_proj_layers])
        self.lateral_convs = nn.ModuleList(
            ConvNormAct(channels, channels, 1, padding=0, activation=config.activation_function)
            for _ in range(self.num_levels - 1)
        )
        self.fpn_blocks = nn.ModuleList([CSPRepLayer(config) for _ in range(self.num_levels - 1)])
        self.downsample_convs = nn.ModuleList(
            ConvNormAct(channels, channels, 3, stride=2, activation=config.activation_function)
            for _ in range(self.num_levels - 1)
        )
        self.pan_blocks = nn.ModuleList([CSPRepLayer(config) for _ in range(self.num_levels - 1)])

    def forward(self, feature_maps):
        feature_maps = list(feature_maps)
        for index, level in enumerate(self.encode_proj_layers):
            feature_maps[level] = self.aifi[index](feature_maps[level])
        fpn = [feature_maps[-1]]
        for index, (lateral, block) in enumerate(zip(self.lateral_convs, self.fpn_blocks)):
            top = lateral(fpn[-1])
            fpn[-1] = top
            upsampled = F.interpolate(top, scale_factor=2.0, mode="nearest")
            fpn.append(block(torch.cat([upsampled, feature_maps[self.num_levels - index - 2]], dim=1)))
        fpn.reverse()
        pan = [fpn[0]]
        for index, (downsample, block) in enumerate(zip(self.downsample_convs, self.pan_blocks)):
            pan.append(block(torch.cat([downsample(pan[-1]), fpn[index + 1]], dim=1)))
        return pan
