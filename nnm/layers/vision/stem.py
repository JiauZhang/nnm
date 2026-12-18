import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.conv import PaddleConv


def pad_bottom_right(hidden):
    return F.pad(hidden, (0, 1, 0, 1))


class PPLCNetStem(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, *, activation, lab):
        super().__init__()
        self.input_conv = PaddleConv(in_channels, mid_channels, 3, stride=2, activation=activation, lab=lab)
        self.branch_reduce = PaddleConv(mid_channels, mid_channels // 2, 2, padding=0, activation=activation, lab=lab)
        self.branch_expand = PaddleConv(mid_channels // 2, mid_channels, 2, padding=0, activation=activation, lab=lab)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, ceil_mode=True)
        self.fusion_conv = PaddleConv(mid_channels * 2, mid_channels, 3, stride=2, activation=activation, lab=lab)
        self.output_conv = PaddleConv(mid_channels, out_channels, 1, activation=activation, lab=lab)

    def forward(self, hidden):
        hidden = pad_bottom_right(self.input_conv(hidden))
        branch = self.branch_expand(pad_bottom_right(self.branch_reduce(hidden)))
        return self.output_conv(self.fusion_conv(torch.cat([self.pool(hidden), branch], dim=1)))


class PPLCNetLightStem(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, *, activation, lab):
        super().__init__()
        self.input_conv = PaddleConv(in_channels, mid_channels, 3, stride=2, activation=None, lab=lab)
        self.output_conv = PaddleConv(mid_channels, out_channels, 3, stride=2, activation=None, lab=lab)

    def forward(self, hidden):
        return self.output_conv(F.gelu(self.input_conv(hidden)))
