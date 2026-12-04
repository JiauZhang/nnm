import torch
from torch import nn

from nnm.layers.drop import DropPath

from .conv import PaddleConv
from .pp_lcnet import PPLCNetStem


class HGNetV2Conv(nn.Module):
    """Single conv for plain stages, 1x1 projection plus depthwise conv for light stages."""

    def __init__(self, in_channels, out_channels, kernel_size, *, light, activation, lab):
        super().__init__()
        self.channel_conv = PaddleConv(in_channels, out_channels, 1, activation=None, lab=lab) if light else None
        self.spatial_conv = PaddleConv(
            out_channels if light else in_channels,
            out_channels,
            kernel_size,
            groups=out_channels if light else 1,
            activation=activation,
            lab=lab,
        )

    def forward(self, hidden):
        if self.channel_conv is not None:
            hidden = self.channel_conv(hidden)
        return self.spatial_conv(hidden)


class HGNetV2Block(nn.Module):
    def __init__(
        self, in_channels, mid_channels, out_channels, num_layers, *, kernel_size, light, residual, lab, drop_path, activation
    ):
        super().__init__()
        self.residual = residual
        self.layers = nn.ModuleList(
            HGNetV2Conv(
                in_channels if index == 0 else mid_channels,
                mid_channels,
                kernel_size,
                light=light,
                activation=activation,
                lab=lab,
            )
            for index in range(num_layers)
        )
        total_channels = in_channels + num_layers * mid_channels
        self.aggregation = nn.Sequential(
            PaddleConv(total_channels, out_channels // 2, 1, lab=lab),
            PaddleConv(out_channels // 2, out_channels, 1, lab=lab),
        )
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()

    def forward(self, hidden):
        identity = hidden
        outputs = [hidden]
        for layer in self.layers:
            hidden = layer(hidden)
            outputs.append(hidden)
        hidden = self.aggregation(torch.cat(outputs, dim=1))
        return self.drop_path(hidden) + identity if self.residual else hidden


class HGNetV2Stage(nn.Module):
    def __init__(self, in_channels, config, *, activation, lab):
        super().__init__()
        self.downsample = (
            PaddleConv(
                in_channels, in_channels, 3, stride=config.downsample_stride, groups=in_channels, activation=None, lab=lab
            )
            if config.downsample
            else nn.Identity()
        )
        blocks = []
        channels = in_channels
        for index in range(config.num_blocks):
            blocks.append(
                HGNetV2Block(
                    channels,
                    config.mid_channels,
                    config.out_channels,
                    config.num_layers,
                    kernel_size=config.kernel_size,
                    light=config.light,
                    residual=index != 0,
                    lab=lab,
                    drop_path=config.drop_path,
                    activation=activation,
                )
            )
            channels = config.out_channels
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = config.out_channels

    def forward(self, hidden):
        hidden = self.downsample(hidden)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden


class HGNetV2(nn.Module):
    def __init__(self, config):
        super().__init__()
        lab = config.use_learnable_affine_block
        in_channels, mid_channels, stem_channels = config.stem_channels
        self.stem = PPLCNetStem(in_channels, mid_channels, stem_channels, activation=config.hidden_act, lab=lab)
        stages = []
        channels = stem_channels
        for stage_config in config.stages:
            stage = HGNetV2Stage(channels, stage_config, activation=config.hidden_act, lab=lab)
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
