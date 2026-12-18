import math

import torch
from torch import nn

from nnm.layers.activation import Snake
from nnm.pretrained import PretrainedModel


class DACResidualUnit(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        padding = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake(channels),
            nn.Conv1d(channels, channels, kernel_size=7, dilation=dilation, padding=padding),
            Snake(channels),
            nn.Conv1d(channels, channels, kernel_size=1),
        )

    def forward(self, hidden):
        output = self.block(hidden)
        padding = (hidden.shape[-1] - output.shape[-1]) // 2
        if padding > 0:
            hidden = hidden[..., padding:-padding]
        return hidden + output


class DACEncoderBlock(nn.Module):
    def __init__(self, channels, stride):
        super().__init__()
        half = channels // 2
        self.block = nn.Sequential(
            DACResidualUnit(half, dilation=1),
            DACResidualUnit(half, dilation=3),
            DACResidualUnit(half, dilation=9),
            Snake(half),
            nn.Conv1d(half, channels, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
        )

    def forward(self, hidden):
        return self.block(hidden)


class DACEncoder(nn.Module):
    def __init__(self, in_channels, d_model, strides, d_latent):
        super().__init__()
        layers = [nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3)]
        channels = d_model
        for stride in strides:
            channels *= 2
            layers.append(DACEncoderBlock(channels, stride))
        layers += [Snake(channels), nn.Conv1d(channels, d_latent, kernel_size=3, padding=1)]
        self.block = nn.Sequential(*layers)
        self.out_channels = d_latent

    def forward(self, hidden):
        return self.block(hidden)


class DACDecoderBlock(nn.Module):
    def __init__(self, input_channels, output_channels, stride):
        super().__init__()
        self.block = nn.Sequential(
            Snake(input_channels),
            nn.ConvTranspose1d(
                input_channels,
                output_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            DACResidualUnit(output_channels, dilation=1),
            DACResidualUnit(output_channels, dilation=3),
            DACResidualUnit(output_channels, dilation=9),
        )

    def forward(self, hidden):
        return self.block(hidden)


class DACDecoder(nn.Module):
    def __init__(self, input_channels, channels, rates, out_channels):
        super().__init__()
        layers = [nn.Conv1d(input_channels, channels, kernel_size=7, padding=3)]
        for index, stride in enumerate(rates):
            layers.append(DACDecoderBlock(channels // 2**index, channels // 2 ** (index + 1), stride))
        tail = channels // 2 ** len(rates)
        layers += [Snake(tail), nn.Conv1d(tail, out_channels, kernel_size=7, padding=3), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, hidden):
        return self.model(hidden)


class DacAudioVAE(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.io_channels = config.io_channels
        self.latent_dim = config.latent_dim
        self.norm_latents = config.norm_latents
        self.encoder = DACEncoder(config.io_channels, config.d_model, config.strides, config.encoder_latent)
        self.proj_out = nn.Conv1d(self.encoder.out_channels, 2 * config.latent_dim, kernel_size=1)
        self.decoder = DACDecoder(config.latent_dim, config.channels, config.rates, config.io_channels)
        if self.norm_latents:
            self.register_buffer("latents_mean", torch.tensor(config.latents_mean, dtype=torch.float32))
            self.register_buffer("latents_std", torch.tensor(config.latents_var, dtype=torch.float32).sqrt())

    def encode(self, audio):
        latents = self.proj_out(self.encoder(audio)).chunk(2, dim=1)[0]
        if self.norm_latents:
            latents = (latents - self.latents_mean.view(1, -1, 1)) / self.latents_std.view(1, -1, 1)
        return latents

    def decode(self, latents):
        if self.norm_latents:
            latents = latents * self.latents_std.view(1, -1, 1) + self.latents_mean.view(1, -1, 1)
        return self.decoder(latents)

    def forward(self, audio):
        return self.decode(self.encode(audio))
