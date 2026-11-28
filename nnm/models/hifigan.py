import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm

from nnm.pretrained import PretrainedModel

LRELU_SLOPE = 0.1


def _padding(kernel_size, dilation=1):
    return (kernel_size * dilation - dilation) // 2


class HiFiGANResBlock(nn.Module):
    """Dilated convolution stack: three parallel (dilated conv, pointwise conv)
    pairs summed with a running residual, one per resblock dilation triple."""

    def __init__(self, channels, kernel_size=3, dilations=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        dilation=dilation,
                        padding=_padding(kernel_size, dilation),
                    )
                )
                for dilation in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [weight_norm(nn.Conv1d(channels, channels, kernel_size, padding=_padding(kernel_size))) for _ in dilations]
        )

    def forward(self, hidden):
        for conv1, conv2 in zip(self.convs1, self.convs2):
            residual = F.leaky_relu(hidden, LRELU_SLOPE)
            residual = conv2(F.leaky_relu(conv1(residual), LRELU_SLOPE))
            hidden = residual + hidden
        return hidden


class HiFiGAN(PretrainedModel):
    """HiFi-GAN generator: mel spectrogram to waveform.

    The upsampling stack (transposed convolution plus a bank of multi-receptive-field
    residual blocks) is the template every later neural vocoder copies. Names mirror
    the upstream checkpoint so weights load without a mapping.
    """

    module_name = "hifigan"
    weight_pattern = "pytorch_model.bin"

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.num_kernels = len(config.resblock_kernel_sizes)
        self.num_upsamples = len(config.upsample_rates)
        self.upsample_rates = tuple(config.upsample_rates)
        self.conv_pre = weight_norm(nn.Conv1d(config.model_in_dim, config.upsample_initial_channel, 7, padding=3))
        self.ups = nn.ModuleList(
            [
                weight_norm(
                    nn.ConvTranspose1d(
                        config.upsample_initial_channel // (2**index),
                        config.upsample_initial_channel // (2 ** (index + 1)),
                        kernel,
                        stride,
                        padding=(kernel - stride) // 2,
                    )
                )
                for index, (stride, kernel) in enumerate(zip(config.upsample_rates, config.upsample_kernel_sizes))
            ]
        )
        self.resblocks = nn.ModuleList(
            [
                HiFiGANResBlock(config.upsample_initial_channel // (2 ** (index + 1)), kernel, dilations)
                for index in range(self.num_upsamples)
                for kernel, dilations in zip(config.resblock_kernel_sizes, config.resblock_dilation_sizes)
            ]
        )
        channels = config.upsample_initial_channel // (2**self.num_upsamples)
        self.conv_post = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, mel):
        hidden = self.conv_pre(mel)
        for index in range(self.num_upsamples):
            hidden = F.leaky_relu(hidden, LRELU_SLOPE)
            hidden = self.ups[index](hidden)
            stacked = None
            for offset in range(self.num_kernels):
                branch = self.resblocks[index * self.num_kernels + offset](hidden)
                stacked = branch if stacked is None else stacked + branch
            hidden = stacked / self.num_kernels
        hidden = self.conv_post(F.leaky_relu(hidden))
        return torch.tanh(hidden)

    def output_length(self, frames):
        length = frames
        for stride in self.upsample_rates:
            length *= stride
        return length
