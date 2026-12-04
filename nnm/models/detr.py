import math
import torch
import torch.nn.functional as F
from torch import nn


class DetrSinePositionEmbedding(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        if scale is not None and not normalize:
            raise ValueError("normalize should be True if scale is passed")
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2 * math.pi if scale is None else scale

    def encode_boxes(self, boxes):
        dim_t = self.temperature ** (
            2
            * torch.div(torch.arange(self.num_pos_feats, dtype=torch.int64, device=boxes.device), 2, rounding_mode="floor")
            / self.num_pos_feats
        )
        embeddings = []
        for index in range(4):
            angle = boxes[..., index, None] * self.scale / dim_t
            embeddings.append(torch.stack((angle[..., 0::2].sin(), angle[..., 1::2].cos()), dim=-1).flatten(-2))
        y, x, w, h = embeddings
        return torch.cat((y, x, w, h), dim=-1)

    def forward(self, shape, device, dtype, mask=None):
        height, width = shape[-2:]
        if mask is None:
            mask = torch.zeros((1, height, width), device=device, dtype=torch.bool)
        not_mask = (~mask).to(dtype)
        y_embed = not_mask.cumsum(1)
        x_embed = not_mask.cumsum(2)
        eps = 1e-6
        if self.normalize:
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = self.temperature ** (
            2
            * torch.div(torch.arange(self.num_pos_feats, dtype=torch.int64, device=device), 2, rounding_mode="floor")
            / self.num_pos_feats
        )
        pos_x = x_embed[..., None] / dim_t
        pos_y = y_embed[..., None] / dim_t
        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
        return torch.cat((pos_y, pos_x), dim=-1).permute(0, 3, 1, 2)


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


class DetrMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        hidden = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + hidden, hidden + [output_dim]))

    def forward(self, hidden):
        for index, layer in enumerate(self.layers):
            hidden = F.relu(layer(hidden)) if index < self.num_layers - 1 else layer(hidden)
        return hidden
