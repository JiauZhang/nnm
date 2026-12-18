import torch.nn.functional as F
from torch import nn

from nnm.layers.conv import ConvNormAct


class PResNetBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, channels, stride=1, *, first):
        super().__init__()
        out_channels = channels * self.expansion
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2, 0, ceil_mode=True),
                ConvNormAct(in_channels, out_channels, 1, activation=None),
            )
        elif first:
            self.shortcut = ConvNormAct(in_channels, out_channels, 1, stride=stride, activation=None)
        else:
            self.shortcut = nn.Identity()
        self.conv1 = ConvNormAct(in_channels, channels, 3, stride=stride, activation="relu")
        self.conv2 = ConvNormAct(channels, channels, 3, activation=None)

    def forward(self, hidden):
        return F.relu(self.conv2(self.conv1(hidden)) + self.shortcut(hidden))


class PResNetBottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1, *, first):
        super().__init__()
        out_channels = channels * 4
        if stride == 2:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2, 0, ceil_mode=True),
                ConvNormAct(in_channels, out_channels, 1, activation=None) if in_channels != out_channels else nn.Identity(),
            )
        elif in_channels != out_channels:
            self.shortcut = ConvNormAct(in_channels, out_channels, 1, stride=stride, activation=None)
        else:
            self.shortcut = nn.Identity()
        self.conv1 = ConvNormAct(in_channels, channels, 1, activation="relu")
        self.conv2 = ConvNormAct(channels, channels, 3, stride=stride, activation="relu")
        self.conv3 = ConvNormAct(channels, out_channels, 1, activation=None)

    def forward(self, hidden):
        return F.relu(self.conv3(self.conv2(self.conv1(hidden))) + self.shortcut(hidden))


class PResNet(nn.Module):
    ARCHITECTURES = {
        18: ([2, 2, 2, 2], PResNetBasicBlock),
        34: ([3, 4, 6, 3], PResNetBasicBlock),
        50: ([3, 4, 6, 3], PResNetBottleneck),
        101: ([3, 4, 23, 3], PResNetBottleneck),
    }

    def __init__(self, config):
        super().__init__()
        depths, block = self.ARCHITECTURES[config.depth]
        widths = [int(width * config.depth_mult) for width in (64, 128, 256, 512)]
        embedding = widths[0]
        self.stem = nn.Sequential(
            ConvNormAct(3, embedding // 2, 3, stride=2, activation="relu"),
            ConvNormAct(embedding // 2, embedding // 2, 3, activation="relu"),
            ConvNormAct(embedding // 2, embedding, 3, activation="relu"),
        )
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        stages = []
        channels = embedding
        for index, (depth, width) in enumerate(zip(depths, widths)):
            blocks = [
                block(channels, width, stride=2 if index > 0 else 1, first=True),
                *[block(width * block.expansion, width, first=False) for _ in range(depth - 1)],
            ]
            stages.append(nn.Sequential(*blocks))
            channels = width * block.expansion
        self.stages = nn.ModuleList(stages)
        self.return_idx = list(config.return_idx)
        self.channel_list = [width * block.expansion for width in widths]
        self.freeze_at = getattr(config, "freeze_at", -1)
        if self.freeze_at >= 0:
            self.freeze()

    @property
    def out_channels(self):
        return [self.channel_list[index] for index in self.return_idx]

    def freeze(self):
        for module in [self.stem, *self.stages[: self.freeze_at]]:
            for parameter in module.parameters():
                parameter.requires_grad = False

    def forward(self, pixel_values):
        hidden = self.pool(self.stem(pixel_values))
        outputs = []
        for index, stage in enumerate(self.stages):
            hidden = stage(hidden)
            if index in self.return_idx:
                outputs.append(hidden)
        return tuple(outputs)
