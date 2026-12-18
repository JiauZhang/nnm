import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.sinusoidal import sinusoidal_embedding


class LayoutSinePosition(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.encoder_hidden_dim

    def forward(self, hidden, height, width):
        rows = torch.arange(height, device=hidden.device).view(-1, 1).expand(height, width).flatten()
        cols = torch.arange(width, device=hidden.device).view(1, -1).expand(height, width).flatten()
        half = self.hidden_size // 2
        return torch.cat(
            [
                sinusoidal_embedding(rows, half, denominator=half // 2),
                sinusoidal_embedding(cols, half, denominator=half // 2),
            ],
            dim=-1,
        )[None].to(hidden.dtype)


class LayoutWarpHead(nn.Module):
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
