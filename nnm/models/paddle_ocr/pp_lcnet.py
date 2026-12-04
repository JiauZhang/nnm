import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.se import SqueezeExcitationLayer

from .conv import PaddleConv, PaddleDepthwiseConv


def pad_bottom_right(hidden):
    return F.pad(hidden, (0, 1, 0, 1))


class PPLCNetStem(nn.Module):
    """Dual-branch stem: a max-pool path runs alongside two 2x2 convolutions."""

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


class PPLCNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, use_se, reduction, lab):
        super().__init__()
        self.residual = in_channels == out_channels and stride == 1
        self.token_conv = PaddleDepthwiseConv(in_channels, kernel_size, stride, norm=not self.residual)
        self.token_se = SqueezeExcitationLayer(in_channels, reduction=reduction) if use_se else None
        self.channel_conv1 = PaddleConv(in_channels, in_channels * 2, 1, activation=None, lab=lab)
        self.channel_conv2 = PaddleConv(in_channels * 2, out_channels, 1, activation=None, lab=lab)

    def forward(self, hidden):
        hidden = self.token_conv(hidden)
        if self.token_se is not None:
            hidden = self.token_se(hidden)
        residual = hidden
        hidden = self.channel_conv2(F.gelu(self.channel_conv1(hidden)))
        return residual + hidden if self.residual else hidden


class PPLCNetStage(nn.Module):
    def __init__(self, in_channels, blocks, *, activation, lab, reduction):
        super().__init__()
        layers = []
        channels = in_channels
        for block in blocks:
            layers.append(
                PPLCNetBlock(
                    channels,
                    block["out_channels"],
                    block["kernel_size"],
                    block["stride"],
                    block["use_se"],
                    reduction,
                    lab,
                )
            )
            channels = block["out_channels"]
        self.blocks = nn.ModuleList(layers)
        self.out_channels = channels

    def forward(self, hidden):
        for block in self.blocks:
            hidden = block(hidden)
        return hidden


class PPLCNetV4(nn.Module):
    def __init__(self, config):
        super().__init__()
        lab = config.use_learnable_affine_block
        in_channels, mid_channels, stem_channels = config.stem_channels
        stem_cls = PPLCNetStem if config.stem_type == "dual_branch" else PPLCNetLightStem
        self.stem = stem_cls(in_channels, mid_channels, stem_channels, activation=config.hidden_act, lab=lab)
        stages = []
        channels = stem_channels
        for blocks in config.stages:
            stage = PPLCNetStage(channels, blocks, activation=config.hidden_act, lab=lab, reduction=config.reduction)
            stages.append(stage)
            channels = stage.out_channels
        self.stages = nn.ModuleList(stages)
        self.out_indices = config.out_indices
        self.channel_list = [stem_channels] + [stage.out_channels for stage in stages]

    @property
    def out_channels(self):
        return [self.channel_list[index] for index in self.out_indices]

    def forward(self, pixel_values):
        hidden = self.stem(pixel_values)
        hidden_states = [hidden]
        for stage in self.stages:
            hidden = stage(hidden)
            hidden_states.append(hidden)
        return tuple(hidden_states[index] for index in self.out_indices)
