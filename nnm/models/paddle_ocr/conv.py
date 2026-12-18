from torch import nn

from nnm.layers.conv import same_padding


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
