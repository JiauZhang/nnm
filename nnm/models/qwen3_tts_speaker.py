"""ECAPA-TDNN speaker encoder from Qwen3-TTS (x-vector style embeddings).

Consumes log-mel features [B, T, mel_dim] and returns [B, enc_dim]. All convs
are channel-first [B, C, T] with "same" padding (reflect).
"""

import torch
from torch import nn
from torch.nn import functional as F


class TimeDelayNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding="same", padding_mode="reflect")
        self.activation = nn.ReLU()

    def forward(self, hidden):
        return self.activation(self.conv(hidden))


class Res2NetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, scale=8, kernel_size=3, dilation=1):
        super().__init__()
        self.blocks = nn.ModuleList(
            [TimeDelayNetBlock(in_channels // scale, out_channels // scale, kernel_size, dilation) for _ in range(scale - 1)]
        )
        self.scale = scale

    def forward(self, hidden):
        outputs = []
        part_out = None
        for i, part in enumerate(torch.chunk(hidden, self.scale, dim=1)):
            if i == 0:
                out = part
            elif i == 1:
                out = self.blocks[i - 1](part)
            else:
                out = self.blocks[i - 1](part + part_out)
            part_out = out
            outputs.append(out)
        return torch.cat(outputs, dim=1)


class SqueezeExcitationBlock(nn.Module):
    def __init__(self, in_channels, se_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, se_channels, kernel_size=1, padding="same", padding_mode="reflect")
        self.conv2 = nn.Conv1d(se_channels, out_channels, kernel_size=1, padding="same", padding_mode="reflect")

    def forward(self, hidden):
        scale = hidden.mean(dim=2, keepdim=True)
        scale = F.relu(self.conv1(scale))
        scale = torch.sigmoid(self.conv2(scale))
        return hidden * scale


class SqueezeExcitationRes2NetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, *, res2net_scale, se_channels, kernel_size, dilation):
        super().__init__()
        self.tdnn1 = TimeDelayNetBlock(in_channels, out_channels, kernel_size=1, dilation=1)
        self.res2net_block = Res2NetBlock(out_channels, out_channels, res2net_scale, kernel_size, dilation)
        self.tdnn2 = TimeDelayNetBlock(out_channels, out_channels, kernel_size=1, dilation=1)
        self.se_block = SqueezeExcitationBlock(out_channels, se_channels, out_channels)

    def forward(self, hidden):
        residual = hidden
        hidden = self.tdnn1(hidden)
        hidden = self.res2net_block(hidden)
        hidden = self.tdnn2(hidden)
        hidden = self.se_block(hidden)
        return hidden + residual


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, channels, attention_channels):
        super().__init__()
        self.eps = 1e-12
        self.tdnn = TimeDelayNetBlock(channels * 3, attention_channels, 1, 1)
        self.conv = nn.Conv1d(attention_channels, channels, kernel_size=1, padding="same", padding_mode="reflect")

    def forward(self, hidden):
        seq_length = hidden.shape[-1]
        lengths = torch.ones(hidden.shape[0], device=hidden.device)
        mask = torch.arange(seq_length, device=hidden.device, dtype=lengths.dtype).expand(hidden.shape[0], seq_length) < (
            lengths * seq_length
        ).unsqueeze(1)
        mask = mask.unsqueeze(1).to(hidden.dtype)

        total = mask.sum(dim=2, keepdim=True)
        mean, std = self._statistics(hidden, mask / total)
        mean = mean.unsqueeze(2).repeat(1, 1, seq_length)
        std = std.unsqueeze(2).repeat(1, 1, seq_length)
        attention = self.conv(torch.tanh(self.tdnn(torch.cat([hidden, mean, std], dim=1))))
        attention = attention.masked_fill(mask == 0, float("-inf"))
        attention = F.softmax(attention, dim=2)
        mean, std = self._statistics(hidden, attention)
        return torch.cat([mean, std], dim=1).unsqueeze(2)

    def _statistics(self, x, m):
        mean = (m * x).sum(dim=2)
        std = torch.sqrt((m * (x - mean.unsqueeze(2)).pow(2)).sum(dim=2).clamp(self.eps))
        return mean, std


class Qwen3TTSSpeakerEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.blocks = nn.ModuleList(
            [TimeDelayNetBlock(config.mel_dim, config.enc_channels[0], config.enc_kernel_sizes[0], config.enc_dilations[0])]
        )
        for i in range(1, len(config.enc_channels) - 1):
            self.blocks.append(
                SqueezeExcitationRes2NetBlock(
                    config.enc_channels[i - 1],
                    config.enc_channels[i],
                    res2net_scale=config.enc_res2net_scale,
                    se_channels=config.enc_se_channels,
                    kernel_size=config.enc_kernel_sizes[i],
                    dilation=config.enc_dilations[i],
                )
            )
        self.mfa = TimeDelayNetBlock(
            config.enc_channels[-1], config.enc_channels[-1], config.enc_kernel_sizes[-1], config.enc_dilations[-1]
        )
        self.asp = AttentiveStatisticsPooling(config.enc_channels[-1], config.enc_attention_channels)
        self.fc = nn.Conv1d(config.enc_channels[-1] * 2, config.enc_dim, kernel_size=1, padding="same", padding_mode="reflect")

    def forward(self, mel):
        """mel: [B, T, mel_dim] -> speaker embedding [B, enc_dim]."""
        hidden = mel.transpose(1, 2)
        collected = []
        for block in self.blocks:
            hidden = block(hidden)
            collected.append(hidden)
        hidden = self.mfa(torch.cat(collected[1:], dim=1))
        hidden = self.asp(hidden)
        return self.fc(hidden).squeeze(-1)
