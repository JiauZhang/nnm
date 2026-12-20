import torch
from torch import nn
from torch.nn import functional as F


def rms_unit(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5, *, affine=True, zero_centered=False, group_size=None):
        super().__init__()
        self.eps = eps
        self.zero_centered = zero_centered
        self.group_size = group_size
        if affine:
            initial = torch.zeros(dim) if zero_centered else torch.ones(dim)
            self.weight = nn.Parameter(initial)
        else:
            self.register_parameter("weight", None)

    def forward(self, x):
        hidden = x
        if self.group_size is not None:
            hidden = hidden.reshape(*hidden.shape[:-1], -1, self.group_size)
        hidden = rms_unit(hidden.float(), self.eps)
        if self.group_size is not None:
            hidden = hidden.flatten(-2)
        if self.weight is not None:
            weight = self.weight.float() if self.zero_centered else self.weight
            hidden = hidden * (1.0 + weight if self.zero_centered else weight)
        return hidden.to(x.dtype)


class FP32LayerNorm(nn.LayerNorm):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, hidden):
        return super().forward(hidden.float()).type_as(hidden)


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class WeightOnlyLayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


class ZCRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        hidden = rms_unit(x.float(), self.eps)
        return ((1.0 + self.scale.float()) * hidden).type_as(x)


class RMSNormGated(RMSNorm):
    def __init__(self, dim, eps=1e-6, activation="silu"):
        super().__init__(dim, eps=eps)
        self.activation = activation

    def forward(self, x, gate):
        hidden = super().forward(x.float())
        gate = gate.float()
        if self.activation == "silu":
            hidden = hidden * F.silu(gate)
        else:
            hidden = hidden * torch.sigmoid(gate)
        return hidden.to(x.dtype)
