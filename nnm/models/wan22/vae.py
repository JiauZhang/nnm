import torch
import torch.nn.functional as F
from torch import nn

from nnm.pretrained import PretrainedModel

CACHE_T = 2


class CausalConv3d(nn.Conv3d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (self.padding[2], self.padding[2], self.padding[1], self.padding[1], 2 * self.padding[0], 0)
        self.padding = (0, 0, 0)

    def forward(self, hidden, cache=None):
        padding = list(self._padding)
        if cache is not None and self._padding[4] > 0:
            hidden = torch.cat([cache.to(hidden.device), hidden], dim=2)
            padding[4] -= cache.shape[2]
        return super().forward(F.pad(hidden, padding))


class WanVAENorm(nn.Module):
    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        shape = (dim, 1, 1) if images else (dim, 1, 1, 1)
        if not channel_first:
            shape = (dim,)
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, hidden):
        dim = 1 if self.channel_first else -1
        return F.normalize(hidden, dim=dim) * self.scale * self.gamma + self.bias


class Upsample(nn.Upsample):
    def forward(self, hidden):
        return super().forward(hidden.float()).type_as(hidden)


class Resample(nn.Module):
    def __init__(self, dim, mode):
        super().__init__()
        self.dim = dim
        self.mode = mode
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), nn.Conv2d(dim, dim, 3, padding=1)
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), nn.Conv2d(dim, dim, 3, padding=1)
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, hidden, feat_cache=None, feat_idx=(0,)):
        batch, channels, frames, height, width = hidden.size()
        if self.mode == "upsample3d":
            if feat_cache is None:
                hidden = self.time_conv(hidden)
                hidden = (
                    hidden.reshape(batch, 2, channels, frames, height, width)
                    .transpose(1, 2)
                    .reshape(batch, channels, frames * 2, height, width)
                )
        if self.mode == "upsample3d" and feat_cache is not None:
            index = feat_idx[0]
            if feat_cache[index] is None:
                feat_cache[index] = "Rep"
                feat_idx[0] += 1
            else:
                cached = hidden[:, :, -CACHE_T:, :, :].clone()
                if cached.shape[2] < 2 and feat_cache[index] is not None and feat_cache[index] != "Rep":
                    cached = torch.cat([feat_cache[index][:, :, -1, :, :].unsqueeze(2).to(cached.device), cached], dim=2)
                if cached.shape[2] < 2 and feat_cache[index] == "Rep":
                    cached = torch.cat([torch.zeros_like(cached).to(cached.device), cached], dim=2)
                if feat_cache[index] == "Rep":
                    hidden = self.time_conv(hidden)
                else:
                    hidden = self.time_conv(hidden, feat_cache[index])
                feat_cache[index] = cached
                feat_idx[0] += 1
                hidden = (
                    hidden.reshape(batch, 2, channels, frames, height, width)
                    .transpose(1, 2)
                    .reshape(batch, channels, frames * 2, height, width)
                )
        frames = hidden.shape[2]
        hidden = hidden.permute(0, 2, 1, 3, 4).flatten(0, 1)
        hidden = self.resample(hidden)
        hidden = hidden.unflatten(0, (batch, frames)).permute(0, 2, 1, 3, 4)
        if self.mode == "downsample3d" and feat_cache is None:
            hidden = self.time_conv(hidden)
        if self.mode == "downsample3d" and feat_cache is not None:
            index = feat_idx[0]
            if feat_cache[index] is None:
                feat_cache[index] = hidden.clone()
                feat_idx[0] += 1
            else:
                cached = hidden[:, :, -1:, :, :].clone()
                hidden = self.time_conv(torch.cat([feat_cache[index][:, :, -1:, :, :], hidden], 2))
                feat_cache[index] = cached
                feat_idx[0] += 1
        return hidden


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.residual = nn.Sequential(
            WanVAENorm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            WanVAENorm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, hidden, feat_cache=None, feat_idx=(0,)):
        residual = self.shortcut(hidden)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                index = feat_idx[0]
                cached = hidden[:, :, -CACHE_T:, :, :].clone()
                if cached.shape[2] < 2 and feat_cache[index] is not None:
                    cached = torch.cat([feat_cache[index][:, :, -1, :, :].unsqueeze(2).to(cached.device), cached], dim=2)
                hidden = layer(hidden, feat_cache[index])
                feat_cache[index] = cached
                feat_idx[0] += 1
            else:
                hidden = layer(hidden)
        return hidden + residual


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = WanVAENorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)
        nn.init.zeros_(self.proj.weight)

    def forward(self, hidden):
        batch, channels, frames, height, width = hidden.size()
        normed = self.norm(hidden.permute(0, 2, 1, 3, 4).flatten(0, 1))
        query, key, value = (
            self.to_qkv(normed).reshape(batch * frames, 1, channels * 3, -1).permute(0, 1, 3, 2).chunk(3, dim=-1)
        )
        attended = (
            F.scaled_dot_product_attention(query, key, value)
            .squeeze(1)
            .permute(0, 2, 1)
            .reshape(batch * frames, channels, height, width)
        )
        attended = self.proj(attended).unflatten(0, (batch, frames)).permute(0, 2, 1, 3, 4)
        return attended + hidden


def patchify(hidden, patch_size):
    if patch_size == 1:
        return hidden
    batch, channels, frames, height, width = hidden.shape
    hidden = hidden.view(batch, channels, frames, height // patch_size, patch_size, width // patch_size, patch_size)
    hidden = hidden.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    return hidden.view(batch, channels * patch_size * patch_size, frames, height // patch_size, width // patch_size)


def unpatchify(hidden, patch_size):
    if patch_size == 1:
        return hidden
    batch, channels, frames, height, width = hidden.shape
    hidden = hidden.view(batch, channels // patch_size**2, patch_size, patch_size, frames, height, width)
    hidden = hidden.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return hidden.view(batch, channels // patch_size**2, frames, height * patch_size, width * patch_size)


class AvgDown3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, hidden):
        pad = (self.factor_t - hidden.shape[2] % self.factor_t) % self.factor_t
        hidden = F.pad(hidden, (0, 0, 0, 0, pad, 0))
        batch, channels, frames, height, width = hidden.shape
        hidden = hidden.view(
            batch,
            channels,
            frames // self.factor_t,
            self.factor_t,
            height // self.factor_s,
            self.factor_s,
            width // self.factor_s,
            self.factor_s,
        )
        hidden = hidden.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        hidden = hidden.view(
            batch, self.out_channels, self.group_size, frames // self.factor_t, height // self.factor_s, width // self.factor_s
        )
        return hidden.mean(dim=2)


class DupUp3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, hidden, first_chunk=False):
        hidden = hidden.repeat_interleave(self.repeats, dim=1)
        hidden = hidden.view(
            hidden.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            hidden.size(2),
            hidden.size(3),
            hidden.size(4),
        )
        hidden = hidden.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        hidden = hidden.view(
            hidden.size(0),
            self.out_channels,
            hidden.size(2) * self.factor_t,
            hidden.size(4) * self.factor_s,
            hidden.size(6) * self.factor_s,
        )
        if first_chunk:
            hidden = hidden[:, :, self.factor_t - 1 :, :, :]
        return hidden


class Down_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_downsample=False, down_flag=False):
        super().__init__()
        self.avg_shortcut = AvgDown3D(in_dim, out_dim, factor_t=2 if temperal_downsample else 1, factor_s=2 if down_flag else 1)
        layers = []
        for _ in range(mult):
            layers.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim
        if down_flag:
            layers.append(Resample(out_dim, mode="downsample3d" if temperal_downsample else "downsample2d"))
        self.downsamples = nn.Sequential(*layers)

    def forward(self, hidden, feat_cache=None, feat_idx=(0,)):
        original = hidden.clone()
        for layer in self.downsamples:
            hidden = layer(hidden, feat_cache, feat_idx) if isinstance(layer, (ResidualBlock, Resample)) else layer(hidden)
        return hidden + self.avg_shortcut(original)


class Up_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_upsample=False, up_flag=False):
        super().__init__()
        self.avg_shortcut = (
            DupUp3D(in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2 if up_flag else 1) if up_flag else None
        )
        layers = []
        for _ in range(mult):
            layers.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim
        if up_flag:
            layers.append(Resample(out_dim, mode="upsample3d" if temperal_upsample else "upsample2d"))
        self.upsamples = nn.Sequential(*layers)

    def forward(self, hidden, feat_cache=None, feat_idx=(0,), first_chunk=False):
        main = hidden.clone()
        for layer in self.upsamples:
            main = layer(main, feat_cache, feat_idx) if isinstance(layer, (ResidualBlock, Resample)) else layer(main)
        if self.avg_shortcut is None:
            return main
        return main + self.avg_shortcut(hidden, first_chunk)


class Encoder3d(nn.Module):
    def __init__(self, dim=128, z_dim=4, dim_mult=None, num_res_blocks=2, temperal_downsample=None, dropout=0.0):
        super().__init__()
        dim_mult = dim_mult or [1, 2, 4, 4]
        temperal_downsample = temperal_downsample or [True, True, False]
        dims = [dim * unit for unit in [1] + dim_mult]
        self.temperal_downsample = temperal_downsample
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)
        blocks = []
        for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            blocks.append(
                Down_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temperal_downsample=temperal_downsample[index] if index < len(temperal_downsample) else False,
                    down_flag=index != len(dim_mult) - 1,
                )
            )
        self.downsamples = nn.Sequential(*blocks)
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout), AttentionBlock(out_dim), ResidualBlock(out_dim, out_dim, dropout)
        )
        self.head = nn.Sequential(WanVAENorm(out_dim, images=False), nn.SiLU(), CausalConv3d(out_dim, z_dim, 3, padding=1))

    def forward(self, hidden, feat_cache=None, feat_idx=(0,)):
        if feat_cache is not None:
            index = feat_idx[0]
            cached = hidden[:, :, -CACHE_T:, :, :].clone()
            if cached.shape[2] < 2 and feat_cache[index] is not None:
                cached = torch.cat([feat_cache[index][:, :, -1, :, :].unsqueeze(2).to(cached.device), cached], dim=2)
            hidden = self.conv1(hidden, feat_cache[index])
            feat_cache[index] = cached
            feat_idx[0] += 1
        else:
            hidden = self.conv1(hidden)
        for layer in self.downsamples:
            hidden = layer(hidden, feat_cache, feat_idx) if feat_cache is not None else layer(hidden)
        for layer in self.middle:
            hidden = (
                layer(hidden, feat_cache, feat_idx)
                if isinstance(layer, ResidualBlock) and feat_cache is not None
                else layer(hidden)
            )
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                index = feat_idx[0]
                cached = hidden[:, :, -CACHE_T:, :, :].clone()
                if cached.shape[2] < 2 and feat_cache[index] is not None:
                    cached = torch.cat([feat_cache[index][:, :, -1, :, :].unsqueeze(2).to(cached.device), cached], dim=2)
                hidden = layer(hidden, feat_cache[index])
                feat_cache[index] = cached
                feat_idx[0] += 1
            else:
                hidden = layer(hidden)
        return hidden


class Decoder3d(nn.Module):
    def __init__(self, dim=128, z_dim=4, dim_mult=None, num_res_blocks=2, temperal_upsample=None, dropout=0.0):
        super().__init__()
        dim_mult = dim_mult or [1, 2, 4, 4]
        temperal_upsample = temperal_upsample or [False, True, True]
        dims = [dim * unit for unit in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout), AttentionBlock(dims[0]), ResidualBlock(dims[0], dims[0], dropout)
        )
        blocks = []
        for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            blocks.append(
                Up_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temperal_upsample=temperal_upsample[index] if index < len(temperal_upsample) else False,
                    up_flag=index != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*blocks)
        self.head = nn.Sequential(WanVAENorm(out_dim, images=False), nn.SiLU(), CausalConv3d(out_dim, 12, 3, padding=1))

    def forward(self, hidden, feat_cache=None, feat_idx=(0,), first_chunk=False):
        if feat_cache is not None:
            index = feat_idx[0]
            cached = hidden[:, :, -CACHE_T:, :, :].clone()
            if cached.shape[2] < 2 and feat_cache[index] is not None:
                cached = torch.cat([feat_cache[index][:, :, -1, :, :].unsqueeze(2).to(cached.device), cached], dim=2)
            hidden = self.conv1(hidden, feat_cache[index])
            feat_cache[index] = cached
            feat_idx[0] += 1
        else:
            hidden = self.conv1(hidden)
        for layer in self.middle:
            hidden = (
                layer(hidden, feat_cache, feat_idx)
                if isinstance(layer, ResidualBlock) and feat_cache is not None
                else layer(hidden)
            )
        for layer in self.upsamples:
            hidden = layer(hidden, feat_cache, feat_idx, first_chunk) if feat_cache is not None else layer(hidden)
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                index = feat_idx[0]
                cached = hidden[:, :, -CACHE_T:, :, :].clone()
                if cached.shape[2] < 2 and feat_cache[index] is not None:
                    cached = torch.cat([feat_cache[index][:, :, -1, :, :].unsqueeze(2).to(cached.device), cached], dim=2)
                hidden = layer(hidden, feat_cache[index])
                feat_cache[index] = cached
                feat_idx[0] += 1
            else:
                hidden = layer(hidden)
        return hidden


def count_causal_convs(module):
    return sum(1 for layer in module.modules() if isinstance(layer, CausalConv3d))


class Wan22VAE(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        dim_mult = list(config.dim_mult)
        temperal_downsample = list(config.temperal_downsample)
        self.z_dim = config.z_dim
        self.encoder = Encoder3d(
            config.dim, config.z_dim * 2, dim_mult, config.num_res_blocks, temperal_downsample, config.dropout
        )
        self.conv1 = CausalConv3d(config.z_dim * 2, config.z_dim * 2, 1)
        self.conv2 = CausalConv3d(config.z_dim, config.z_dim, 1)
        self.decoder = Decoder3d(
            config.dec_dim, config.z_dim, dim_mult, config.num_res_blocks, temperal_downsample[::-1], config.dropout
        )
        self.register_buffer(
            "latents_mean", torch.tensor(config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "latents_std", torch.tensor(config.latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False
        )
        self._encoder_cache = []
        self._decoder_cache = []

    def clear_cache(self):
        self._encoder_cache = [None] * count_causal_convs(self.encoder)
        self._decoder_cache = [None] * count_causal_convs(self.decoder)

    def encode(self, video):
        self.clear_cache()
        hidden = patchify(video, 2)
        frames = hidden.shape[2]
        pieces = []
        for index in range(1 + (frames - 1) // 4):
            window = hidden[:, :, :1] if index == 0 else hidden[:, :, 1 + 4 * (index - 1) : 1 + 4 * index]
            pieces.append(self.encoder(window, self._encoder_cache, [0]))
        mu = self.conv1(torch.cat(pieces, dim=2)).chunk(2, dim=1)[0]
        self.clear_cache()
        return (mu - self.latents_mean) / self.latents_std

    def decode(self, latents):
        self.clear_cache()
        hidden = self.conv2(latents * self.latents_std + self.latents_mean)
        pieces = []
        for index in range(hidden.shape[2]):
            window = hidden[:, :, index : index + 1]
            pieces.append(self.decoder(window, self._decoder_cache, [0], first_chunk=index == 0))
        out = unpatchify(torch.cat(pieces, dim=2), 2)
        self.clear_cache()
        return out


class Wan22LightDecoder(PretrainedModel):
    def __init__(self, config):
        self.config = config
        super().__init__()
        dim_mult = list(config.dim_mult)
        temperal_downsample = list(config.temperal_downsample)
        self.z_dim = config.z_dim
        self.conv2 = CausalConv3d(config.z_dim, config.z_dim, 1)
        self.decoder = Decoder3d(
            config.dec_dim, config.z_dim, dim_mult, config.num_res_blocks, temperal_downsample[::-1], config.dropout
        )
        self.register_buffer(
            "latents_mean", torch.tensor(config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "latents_std", torch.tensor(config.latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False
        )
        self._decoder_cache = []

    def clear_cache(self):
        self._decoder_cache = [None] * count_causal_convs(self.decoder)

    def decode(self, latents):
        self.clear_cache()
        hidden = self.conv2(latents * self.latents_std + self.latents_mean)
        pieces = []
        for index in range(hidden.shape[2]):
            window = hidden[:, :, index : index + 1]
            pieces.append(self.decoder(window, self._decoder_cache, [0], first_chunk=index == 0))
        out = unpatchify(torch.cat(pieces, dim=2), 2)
        self.clear_cache()
        return out

    def load_weights(self, reader, config):
        state_keys = set(self.state_dict())
        table = {"model_ema." + ("ae.student." + key).replace(".", ""): key for key in state_keys}
        for key, tensor in reader.tensors():
            if key in state_keys:
                self.set_weight(key, tensor)
            elif key in table:
                self.set_weight(table[key], tensor)
