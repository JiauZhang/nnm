import math
import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.activation import get_activation
from nnm.layers.mlp import MLP
from nnm.layers.norm import LayerNorm2d
from nnm.layers.scale import LayerScale


class CXBlock(nn.Module):
    def __init__(self, dim, kernel_size=7, padding=3, layer_scale_init_value=1e-6, use_dwconv=True):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, padding=padding, groups=dim if use_dwconv else 1)
        self.norm = LayerNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.layer_scale = LayerScale(dim, layer_scale_init_value, spatial=True) if layer_scale_init_value else nn.Identity()

    def forward(self, hidden):
        residual = hidden
        hidden = self.dwconv(hidden)
        hidden = self.norm(hidden).permute(0, 2, 3, 1)
        hidden = self.pwconv2(self.act(self.pwconv1(hidden)))
        hidden = self.layer_scale(hidden.permute(0, 3, 1, 2))
        return residual + hidden


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        groups=1,
        *,
        padding=None,
        bias=False,
        activation="gelu",
        conv_transpose=False,
    ):
        super().__init__()
        padding = kernel_size // 2 if padding is None else padding
        conv = nn.ConvTranspose2d if conv_transpose else nn.Conv2d
        self.conv = conv(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = get_activation(activation) if activation is not None else nn.Identity()

    def forward(self, hidden):
        return self.act(self.bn(self.conv(hidden)))


def same_padding(kernel_size):
    if isinstance(kernel_size, int):
        return (kernel_size - 1) // 2
    return tuple((size - 1) // 2 for size in kernel_size)


class LearnableAffineBlock(nn.Module):
    def __init__(self, scale_value=1.0, bias_value=0.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([scale_value]))
        self.bias = nn.Parameter(torch.tensor([bias_value]))

    def forward(self, hidden):
        return self.scale * hidden + self.bias


class PaddleConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        groups=1,
        *,
        padding=None,
        bias=False,
        activation="relu",
        lab=False,
        conv_transpose=False,
    ):
        super().__init__()
        self.conv_norm_act = ConvNormAct(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            groups=groups,
            padding=same_padding(kernel_size) if padding is None else padding,
            bias=bias,
            activation=activation,
            conv_transpose=conv_transpose,
        )
        self.lab = LearnableAffineBlock() if activation is not None and lab else None

    def forward(self, hidden):
        hidden = self.conv_norm_act(hidden)
        return hidden if self.lab is None else self.lab(hidden)


class ConvFFN(nn.Module):
    def __init__(self, channels, hidden_channels, dropout=0.0, norm=True):
        super().__init__()
        self.conv = (
            ConvNormAct(channels, channels, 7, groups=channels, activation=None)
            if norm
            else nn.Sequential(nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=False))
        )
        self.fc1 = nn.Conv2d(channels, hidden_channels, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden):
        hidden = self.dropout(self.act(self.fc1(self.conv(hidden))))
        return self.dropout(self.fc2(hidden))


class ResBlock2D(nn.Module):
    def __init__(self, channels, norm_eps=1e-6):
        super().__init__()
        self.norm1 = LayerNorm2d(channels, eps=norm_eps)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = LayerNorm2d(channels, eps=norm_eps)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        hidden = F.silu(self.norm1(x))
        hidden = self.conv1(hidden)
        hidden = F.silu(self.norm2(hidden))
        return x + self.conv2(hidden)


class ShortConv(nn.Module):
    def __init__(self, hidden_size, kernel_size, bias=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size,
            groups=hidden_size,
            bias=bias,
            padding=kernel_size - 1,
        )
        self.in_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=bias)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

    def forward(self, hidden_states, cache=None, attn_mask=None):
        seq_len = hidden_states.shape[1]
        if attn_mask is not None:
            hidden_states = hidden_states * attn_mask[:, :, None].to(hidden_states.dtype)
        gate, scale, value = self.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
        hidden = gate * value
        if attn_mask is not None:
            hidden = hidden * attn_mask[:, None, :].to(hidden.dtype)

        if cache is not None:
            previous = None if cache.is_empty() else cache.state
            combined = hidden if previous is None else torch.cat([previous, hidden], dim=-1)
            combined = F.pad(combined, (self.kernel_size - 1, 0))
            conv_out = F.conv1d(combined, self.conv.weight, self.conv.bias, groups=self.hidden_size)
            conv_out = conv_out[..., -seq_len:]
            cache.update(hidden)
        else:
            conv_out = self.conv(hidden)[..., :seq_len]

        return self.out_proj((scale * conv_out).transpose(-1, -2).contiguous())


class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, stride=1, groups=1, bias=True, pad_mode="constant"):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, groups=groups, bias=bias
        )
        self.stride = stride
        self.pad_mode = pad_mode
        self.kernel_size = (kernel_size - 1) * dilation + 1
        self.padding = self.kernel_size - self.stride

    def extra_padding(self, length):
        frames = (length - self.kernel_size + self.padding) / self.stride + 1
        ideal = (math.ceil(frames) - 1) * self.stride + (self.kernel_size - self.padding)
        return ideal - length

    def forward(self, hidden):
        extra = (self.padding, self.extra_padding(hidden.shape[-1]))
        if self.pad_mode == "constant":
            hidden = F.pad(hidden, extra, value=0)
        else:
            hidden = F.pad(hidden, extra, mode=self.pad_mode)
        return self.conv(hidden).contiguous()

    def apply_weight_norm(self):
        self.conv = torch.nn.utils.parametrizations.weight_norm(self.conv)
        return self


class CausalConvTranspose1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride)
        self.right_pad = int(kernel_size - stride)

    def forward(self, hidden):
        hidden = self.conv(hidden)
        if self.right_pad > 0:
            hidden = hidden[..., : hidden.shape[-1] - self.right_pad]
        return hidden.contiguous()

    def apply_weight_norm(self):
        self.conv = torch.nn.utils.parametrizations.weight_norm(self.conv)
        return self


class CausalConvNeXtBlock(nn.Module):
    def __init__(self, dim, kernel_size=7):
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, kernel_size=kernel_size, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, 4 * dim, activation="gelu", bias=True)
        self.layer_scale = LayerScale(dim, 1e-6)

    def forward(self, hidden):
        residual = hidden
        hidden = self.dwconv(hidden).permute(0, 2, 1)
        hidden = self.layer_scale(self.mlp(self.norm(hidden))).permute(0, 2, 1)
        return residual + hidden
