import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.conv import ConvNormAct
from nnm.layers.se import SqueezeExcitation
from nnm.pretrained import PretrainedModel

from .conv import PaddleConv, same_padding
from .pp_lcnet import PPLCNetV4


class PPOCRLateralConv(nn.Module):
    def __init__(self, in_channels, out_channels, reduction):
        super().__init__()
        self.in_conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.squeeze_excitation = SqueezeExcitation(out_channels, reduction=reduction)

    def forward(self, hidden):
        hidden = self.in_conv(hidden)
        return hidden + self.squeeze_excitation(hidden)


class PPOCRSmoothConv(nn.Module):
    def __init__(self, channels, kernel_size, reduction):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(
            channels, channels, kernel_size, padding=same_padding(kernel_size), groups=channels, bias=True
        )
        self.squeeze_excitation = SqueezeExcitation(channels // 4, reduction=reduction)
        self.pointwise_conv = nn.Conv2d(channels, channels // 4, 1, bias=False)

    def forward(self, hidden):
        hidden = self.pointwise_conv(self.depthwise_conv(hidden))
        return hidden + self.squeeze_excitation(hidden)


class PPOCRIntraclassBlock(nn.Module):
    def __init__(self, channels, reduce_factor, kernels):
        super().__init__()
        reduced = channels // reduce_factor
        self.reduce_conv = nn.Conv2d(channels, reduced, 1, bias=True)
        self.axis_convs = nn.ModuleDict(
            {
                axis: nn.ModuleList(
                    nn.Conv2d(reduced, reduced, kernel, padding=same_padding(kernel), bias=True) for kernel in scales.values()
                )
                for axis, scales in kernels.items()
            }
        )
        self.output_conv = PaddleConv(reduced, channels, 1, bias=True, activation="relu")
        self.num_scales = len(next(iter(kernels.values())))

    def forward(self, hidden):
        residual = hidden
        hidden = self.reduce_conv(hidden)
        for index in range(self.num_scales):
            hidden = sum(convs[index](hidden) for convs in self.axis_convs.values())
        return residual + self.output_conv(hidden)


class PPOCRRSEFPN(nn.Module):
    def __init__(self, config, in_channels):
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            PPOCRLateralConv(channels, config.out_channels, config.reduction) for channels in in_channels
        )
        self.smooth_convs = nn.ModuleList(
            PPOCRSmoothConv(config.out_channels, config.dilated_kernel_size, config.reduction) for _ in in_channels
        )
        self.interpolate_mode = config.interpolate_mode
        self.upsample_scales = config.upsample_scales

    def forward(self, feature_maps):
        fused = [conv(feature) for conv, feature in zip(self.lateral_convs, feature_maps)]
        for index in range(len(fused) - 2, -1, -1):
            fused[index] = fused[index] + F.interpolate(fused[index + 1], scale_factor=2, mode=self.interpolate_mode)
        fused = [conv(feature) for conv, feature in zip(self.smooth_convs, fused)]
        upsampled = [
            F.interpolate(feature, scale_factor=scale, mode=self.interpolate_mode) if scale > 1 else feature
            for feature, scale in zip(fused, self.upsample_scales)
        ]
        return torch.cat(upsampled[::-1], dim=1)


class PPOCRIntraclassFPN(nn.Module):
    def __init__(self, config, in_channels):
        super().__init__()
        channels = config.out_channels
        self.num_levels = len(in_channels)
        self.input_proj = nn.ModuleList(nn.Conv2d(source, channels, 1, bias=False) for source in in_channels)
        self.feature_proj = nn.ModuleList(nn.Conv2d(channels, channels // 4, 9, padding=4, bias=True) for _ in in_channels)
        self.downsample_convs = nn.ModuleList(
            nn.Conv2d(channels // 4, channels // 4, 3, padding=1, stride=2, bias=False) for _ in range(self.num_levels - 1)
        )
        self.smooth_convs = nn.ModuleList(nn.Conv2d(channels // 4, channels // 4, 9, padding=4, bias=True) for _ in in_channels)
        self.intraclass_blocks = nn.ModuleList(
            PPOCRIntraclassBlock(channels // 4, config.intraclass.reduce_factor, config.intraclass.kernels) for _ in in_channels
        )
        self.interpolate_mode = config.interpolate_mode
        self.upsample_scales = config.upsample_scales

    def forward(self, feature_maps):
        adjusted = [conv(feature) for conv, feature in zip(self.input_proj, feature_maps)]
        top_down = [None] * self.num_levels
        top_down[-1] = adjusted[-1]
        for index in range(self.num_levels - 2, -1, -1):
            top_down[index] = adjusted[index] + F.interpolate(top_down[index + 1], scale_factor=2, mode=self.interpolate_mode)
        projected = [conv(feature) for conv, feature in zip(self.feature_proj, top_down)]
        bottom_up = [projected[0]]
        for index in range(1, self.num_levels):
            bottom_up.append(projected[index] + self.downsample_convs[index - 1](bottom_up[index - 1]))
        refined = [block(conv(feature)) for block, conv, feature in zip(self.intraclass_blocks, self.smooth_convs, bottom_up)]
        upsampled = [
            F.interpolate(feature, scale_factor=scale, mode=self.interpolate_mode) if scale > 1 else feature
            for feature, scale in zip(refined, self.upsample_scales)
        ]
        return torch.cat(upsampled[::-1], dim=1)


class PPOCRDBHead(nn.Module):
    def __init__(self, config, in_channels):
        super().__init__()
        kernel_list = config.kernel_list
        reduced = in_channels // 4
        self.down_conv = ConvNormAct(
            in_channels, reduced, kernel_list[0], padding=same_padding(kernel_list[0]), activation="relu"
        )
        self.up_conv = ConvNormAct(
            reduced, reduced, kernel_list[1], stride=2, padding=1, bias=True, activation="relu", conv_transpose=True
        )
        self.map_conv = nn.ConvTranspose2d(reduced, 1, kernel_list[2], stride=2)

    def forward(self, hidden):
        hidden = self.up_conv(self.down_conv(hidden))
        return self.map_conv(hidden)


class PPOCRV6DetRSEFPN(PretrainedModel):
    module_name = "pp_ocrv6_det_rse_fpn"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = PPLCNetV4(config.backbone_config)
        self.neck = PPOCRRSEFPN(config.neck_config, self.backbone.out_channels)
        self.head = PPOCRDBHead(config.head_config, config.neck_config.out_channels)

    def forward(self, pixel_values):
        return self.head(self.neck(self.backbone(pixel_values))).sigmoid()


class PPOCRV6DetIntraclass(PretrainedModel):
    module_name = "pp_ocrv6_det_intraclass"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = PPLCNetV4(config.backbone_config)
        self.neck = PPOCRIntraclassFPN(config.neck_config, self.backbone.out_channels)
        self.head = PPOCRDBHead(config.head_config, config.neck_config.out_channels)

    def forward(self, pixel_values):
        return self.head(self.neck(self.backbone(pixel_values))).sigmoid()
