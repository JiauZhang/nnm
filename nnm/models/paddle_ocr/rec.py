from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.activation import get_activation
from nnm.layers.attention import SelfAttention
from nnm.layers.mlp import MLP
from nnm.layers.transformer import TransformerBlock
from nnm.pretrained import PretrainedModel

from .conv import PaddleConv
from .pp_lcnet import PPLCNetV4


class SVTRBlock(TransformerBlock):
    def __init__(self, config):
        hidden = config.hidden_size
        super().__init__(
            hidden,
            SelfAttention(hidden, config.num_attention_heads, qkv_bias=config.qkv_bias, o_bias=True, causal=False),
            MLP(hidden, int(hidden * config.mlp_ratio), activation=config.hidden_act),
            norm_layer=partial(nn.LayerNorm, eps=config.layer_norm_eps),
        )


class SVTREncoder(nn.Module):
    def __init__(self, config, in_channels):
        super().__init__()
        hidden = config.hidden_size
        self.shortcut_conv = PaddleConv(in_channels, hidden, 1, activation=config.hidden_act)
        self.channel_conv = PaddleConv(in_channels, hidden, 1, activation=config.hidden_act)
        self.spatial_conv = PaddleConv(hidden, hidden, config.conv_kernel_size, groups=hidden, activation=config.hidden_act)
        self.svtr_blocks = nn.ModuleList([SVTRBlock(config) for _ in range(config.depth)])
        self.norm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)

    def forward(self, hidden_states):
        residual = self.shortcut_conv(hidden_states)
        hidden = self.channel_conv(hidden_states)
        hidden = hidden + self.spatial_conv(hidden)
        batch, channels, height, width = hidden.shape
        hidden = hidden.flatten(2).transpose(1, 2)
        for block in self.svtr_blocks:
            hidden = block(hidden)
        hidden = self.norm(hidden).view(batch, height, width, channels).permute(0, 3, 1, 2)
        return (hidden + residual).reshape(batch, channels, height * width).transpose(1, 2)


class PPOCRSVTRHead(nn.Module):
    def __init__(self, config, in_channels):
        super().__init__()
        self.encoder = SVTREncoder(config, in_channels)
        self.classifier = nn.Linear(config.hidden_size, config.out_channels)

    def forward(self, hidden):
        logits = self.classifier(self.encoder(hidden))
        return F.softmax(logits, dim=-1, dtype=torch.float32).to(logits.dtype)


class PPOCRConvHead(nn.Module):
    def __init__(self, config, in_channels):
        super().__init__()
        self.depthwise_conv = nn.Conv1d(in_channels, in_channels, kernel_size=5, padding=2, groups=in_channels, bias=False)
        self.depthwise_norm = nn.BatchNorm1d(in_channels)
        self.pointwise_conv = nn.Conv1d(in_channels, in_channels, kernel_size=1, bias=False)
        self.pointwise_norm = nn.BatchNorm1d(in_channels)
        self.activation = get_activation("hardswish")
        self.hidden_proj = nn.Linear(in_channels, config.hidden_size)
        self.classifier = nn.Linear(config.hidden_size, config.out_channels)

    def forward(self, hidden):
        batch, channels, _, _ = hidden.shape
        hidden = hidden.reshape(batch, channels, -1)
        hidden = self.activation(self.depthwise_norm(self.depthwise_conv(hidden)))
        hidden = self.activation(self.pointwise_norm(self.pointwise_conv(hidden))).transpose(1, 2)
        logits = self.classifier(self.hidden_proj(hidden))
        return F.softmax(logits, dim=-1, dtype=torch.float32).to(logits.dtype)


class PPOCRV6RecSVTR(PretrainedModel):
    module_name = "pp_ocrv6_rec_svtr"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = PPLCNetV4(config.backbone_config)
        self.head = PPOCRSVTRHead(config.head_config, self.backbone.out_channels[-1])
        self.pool = nn.AvgPool2d((3, 2))

    def forward(self, pixel_values):
        features = self.backbone(pixel_values)
        return self.head(self.pool(features[-1]))


class PPOCRV6RecConv(PretrainedModel):
    module_name = "pp_ocrv6_rec_conv"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = PPLCNetV4(config.backbone_config)
        self.head = PPOCRConvHead(config.head_config, self.backbone.out_channels[-1])
        self.pool = nn.AvgPool2d((3, 2))

    def forward(self, pixel_values):
        features = self.backbone(pixel_values)
        return self.head(self.pool(features[-1]))
