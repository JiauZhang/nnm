import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.activation import get_activation
from nnm.layers.attention import SelfAttention
from nnm.layers.conv import ConvNormAct
from nnm.layers.mlp import MLP
from nnm.layers.sinusoidal import sinusoidal_embedding


class LayoutEncoderLayer(nn.Module):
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


class LayoutAIFI(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.encoder_hidden_dim
        self.layers = nn.ModuleList([LayoutEncoderLayer(config) for _ in range(config.encoder_layers)])

    def forward(self, hidden):
        batch, _, height, width = hidden.shape
        hidden = hidden.flatten(2).transpose(1, 2)
        rows = torch.arange(height, device=hidden.device).view(-1, 1).expand(height, width).flatten()
        cols = torch.arange(width, device=hidden.device).view(1, -1).expand(height, width).flatten()
        half = self.hidden_size // 2
        pos = torch.cat(
            [
                sinusoidal_embedding(rows, half, denominator=half // 2),
                sinusoidal_embedding(cols, half, denominator=half // 2),
            ],
            dim=-1,
        )[None].to(hidden.dtype)
        for layer in self.layers:
            hidden = layer(hidden, pos)
        return hidden.transpose(1, 2).reshape(batch, self.hidden_size, height, width).contiguous()


class LayoutRepVGGBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = int(config.encoder_hidden_dim * config.hidden_expansion)
        self.spatial_conv = ConvNormAct(channels, channels, 3, activation=None, padding=1)
        self.channel_conv = ConvNormAct(channels, channels, 1, activation=None, padding=0)
        self.activation = get_activation(config.activation_function)

    def forward(self, hidden):
        return self.activation(self.spatial_conv(hidden) + self.channel_conv(hidden))


class LayoutCSPRepLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        in_channels = config.encoder_hidden_dim * 2
        out_channels = config.encoder_hidden_dim
        hidden = int(out_channels * config.hidden_expansion)
        activation = config.activation_function
        self.input_conv = ConvNormAct(in_channels, hidden, 1, padding=0, activation=activation)
        self.shortcut_conv = ConvNormAct(in_channels, hidden, 1, padding=0, activation=activation)
        self.bottlenecks = nn.Sequential(*[LayoutRepVGGBlock(config) for _ in range(3)])
        self.output_conv = (
            ConvNormAct(hidden, out_channels, 1, padding=0, activation=activation) if hidden != out_channels else None
        )

    def forward(self, hidden):
        hidden = self.bottlenecks(self.input_conv(hidden)) + self.shortcut_conv(hidden)
        return hidden if self.output_conv is None else self.output_conv(hidden)


class LayoutCCFM(nn.Module):
    """RT-DETR hybrid encoder: AIFI intra-scale interaction plus top-down and bottom-up fusion."""

    def __init__(self, config, in_channels):
        super().__init__()
        channels = config.encoder_hidden_dim
        self.num_levels = len(in_channels)
        self.encode_proj_layers = config.encode_proj_layers
        self.aifi = nn.ModuleList([LayoutAIFI(config) for _ in config.encode_proj_layers])
        self.lateral_convs = nn.ModuleList(
            ConvNormAct(channels, channels, 1, padding=0, activation=config.activation_function)
            for _ in range(self.num_levels - 1)
        )
        self.fpn_blocks = nn.ModuleList([LayoutCSPRepLayer(config) for _ in range(self.num_levels - 1)])
        self.downsample_convs = nn.ModuleList(
            ConvNormAct(channels, channels, 3, stride=2, activation=config.activation_function)
            for _ in range(self.num_levels - 1)
        )
        self.pan_blocks = nn.ModuleList([LayoutCSPRepLayer(config) for _ in range(self.num_levels - 1)])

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


class LayoutWarpHead(nn.Module):
    """Predicts page geometry (roll, shear, kx, ky) by attention pooling over encoder features."""

    def __init__(self, config):
        super().__init__()
        self.num_quadrants = 4
        self.num_bins = config.deform_kbins
        self.bin_range = config.deform_krange
        self.quadrant_angle = 90.0
        self.residual_angle = 45.0
        self.register_buffer("bin_centers", torch.linspace(-self.bin_range, self.bin_range, self.num_bins))
        channels = 1 + self.num_quadrants + 2 + 2 * self.num_bins
        width = config.deform_conv_width
        self.stem_conv = nn.Conv2d(config.encoder_hidden_dim + 2, width, 3, padding=1)
        self.dilated_conv2 = nn.Conv2d(width, width, 3, padding=2, dilation=2)
        self.dilated_conv4 = nn.Conv2d(width, width, 3, padding=4, dilation=4)
        self.output_conv = nn.Conv2d(width, channels, 1)

    def forward(self, features):
        height, width = features.shape[-2:]
        ys = torch.linspace(-1, 1, height, device=features.device, dtype=features.dtype)
        xs = torch.linspace(-1, 1, width, device=features.device, dtype=features.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([grid_x, grid_y]).unsqueeze(0).expand(features.shape[0], -1, -1, -1)
        hidden = self.stem_conv(torch.cat([features, coords], dim=1))
        hidden = F.relu(self.dilated_conv2(F.relu(hidden)))
        hidden = self.output_conv(F.relu(self.dilated_conv4(hidden))).flatten(2).float()
        attention = hidden[:, :1].softmax(dim=-1)
        pooled = (attention * hidden[:, 1:]).sum(-1)
        quadrant_logits, residuals, kx_logits, ky_logits = pooled.split(
            [self.num_quadrants, 2, self.num_bins, self.num_bins], dim=-1
        )
        probabilities = quadrant_logits.softmax(dim=-1)
        quadrant = probabilities.argmax(dim=-1).to(pooled.dtype)
        roll = self.quadrant_angle * quadrant + self.residual_angle * residuals[:, 0]
        roll = (roll + 180.0) % 360.0 - 180.0
        shear = self.residual_angle * residuals[:, 1]
        centers = self.bin_centers.float()
        kx = (kx_logits.softmax(dim=-1) * centers).sum(-1)
        ky = (ky_logits.softmax(dim=-1) * centers).sum(-1)
        return torch.stack([roll, probabilities.amax(-1), shear, kx, ky], dim=-1)
