import torch
from torch import nn

from nnm.layers.conv import ConvNormAct


def same_padding(kernel_size):
    if isinstance(kernel_size, int):
        return (kernel_size - 1) // 2
    return tuple((size - 1) // 2 for size in kernel_size)


class LearnableAffineBlock(nn.Module):
    def __init__(self, scale_value=1.0, bias_value=0.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([scale_value]))
        self.bias = nn.Parameter(torch.tensor([bias_value]))

    def forward(self, hidden):
        return self.scale * hidden + self.bias


class PaddleConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        groups=1,
        *,
        padding=None,
        bias=False,
        activation="relu",
        lab=False,
        conv_transpose=False,
    ):
        super().__init__()
        self.conv_norm_act = ConvNormAct(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            groups=groups,
            act=activation is not None,
            padding=same_padding(kernel_size) if padding is None else padding,
            bias=bias,
            activation=activation,
            conv_transpose=conv_transpose,
        )
        self.lab = LearnableAffineBlock() if activation is not None and lab else None

    def forward(self, hidden):
        hidden = self.conv_norm_act(hidden)
        return hidden if self.lab is None else self.lab(hidden)


class PaddleDepthwiseConv(nn.Module):
    def __init__(self, channels, kernel_size, stride=1, *, norm=True):
        super().__init__()
        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size,
            stride=stride,
            padding=same_padding(kernel_size),
            groups=channels,
            bias=not norm,
        )
        self.bn = nn.BatchNorm2d(channels) if norm else None

    def forward(self, hidden):
        hidden = self.conv(hidden)
        return hidden if self.bn is None else self.bn(hidden)
