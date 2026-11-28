from torch import nn

from nnm.layers.conv import CausalConv1d, CausalConvTranspose1d


def _leaky_relu(channels):
    return nn.LeakyReLU(0.1)


class VocoderResidualUnit(nn.Module):
    def __init__(self, dim, dilation=1, activation=None, kernel_size=7, weight_norm=False):
        super().__init__()
        activation = _leaky_relu if activation is None else activation
        self.act1 = activation(dim)
        self.conv1 = CausalConv1d(dim, dim, kernel_size=kernel_size, dilation=dilation)
        self.act2 = activation(dim)
        self.conv2 = CausalConv1d(dim, dim, kernel_size=1)
        if weight_norm:
            self.conv1.apply_weight_norm()
            self.conv2.apply_weight_norm()

    def forward(self, hidden):
        residual = hidden
        hidden = self.conv2(self.act2(self.conv1(self.act1(hidden))))
        difference = residual.shape[-1] - hidden.shape[-1]
        if difference > 0:
            residual = residual[..., : residual.shape[-1] - difference]
        return residual + hidden


class VocoderUpsampleBlock(nn.Module):
    def __init__(self, in_dim, out_dim, stride, activation, dilations=(1, 3, 9), kernel_size=7, weight_norm=False):
        super().__init__()
        self.block = nn.ModuleList(
            [
                activation(in_dim),
                CausalConvTranspose1d(in_dim, out_dim, kernel_size=2 * stride, stride=stride).apply_weight_norm()
                if weight_norm
                else CausalConvTranspose1d(in_dim, out_dim, kernel_size=2 * stride, stride=stride),
                *[VocoderResidualUnit(out_dim, dilation, activation, kernel_size, weight_norm) for dilation in dilations],
            ]
        )

    def forward(self, hidden):
        for layer in self.block:
            hidden = layer(hidden)
        return hidden
