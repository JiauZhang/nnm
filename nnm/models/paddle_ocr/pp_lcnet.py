import torch.nn.functional as F
from torch import nn

from nnm.layers.conv import PaddleConv
from nnm.layers.se import SqueezeExcitationLayer
from nnm.layers.vision.stem import PPLCNetLightStem, PPLCNetStem

from .conv import PaddleDepthwiseConv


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
