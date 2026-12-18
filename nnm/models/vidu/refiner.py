import hashlib

import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.norm import RMSNorm
from nnm.models.vidu.layers import (
    AdaLN,
    FinalLayer,
    Int8Linear,
    RefinerMLP,
    TimestepEmbedding,
    modulation_buffer,
    scaled_attention,
    split_qkv,
)
from nnm.models.vidu.rotary import apply_rotary, temporal_rotary, video_rotary
from nnm.pretrained import PretrainedModel


def refiner_affine(hidden, modulation, residual=None):
    value = hidden.float()
    normalized = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
    output = (normalized * modulation).to(hidden.dtype)
    if residual is not None:
        output = (residual + output.float()).to(hidden.dtype)
    return output


class RefinerAttention(nn.Module):
    def __init__(self, hidden, heads, avatar):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.x_qkv = Int8Linear(hidden, 3 * hidden)
        self.x_proj = Int8Linear(hidden, hidden)
        self.q_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        self.k_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        if avatar:
            self.a_qkv = Int8Linear(hidden, 3 * hidden)
            self.a_proj = Int8Linear(hidden, hidden)
            self.a_q_layernorm = RMSNorm(self.head_dim, eps=1e-6)
            self.a_k_layernorm = RMSNorm(self.head_dim, eps=1e-6)

    def _project(self, hidden, projection, q_norm, k_norm, phases):
        query, key, value = split_qkv(projection(hidden), self.heads, self.head_dim)
        query = apply_rotary(q_norm(query.float()), phases).to(value.dtype)
        key = apply_rotary(k_norm(key.float()), phases).to(value.dtype)
        return query, key, value

    def forward(self, video, audio, video_rope, audio_rope):
        query, key, value = self._project(video, self.x_qkv, self.q_layernorm, self.k_layernorm, video_rope)
        if audio is None:
            return self.x_proj(scaled_attention(query, key, value)), None
        aq, ak, av = self._project(audio, self.a_qkv, self.a_q_layernorm, self.a_k_layernorm, audio_rope)
        query = torch.cat((query, aq))
        key = torch.cat((key, ak))
        value = torch.cat((value, av))
        output = scaled_attention(query, key, value)
        return self.x_proj(output[: video.shape[0]]), self.a_proj(output[video.shape[0] :])


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, ffn, avatar):
        super().__init__()
        self.self_attention = RefinerAttention(hidden, heads, avatar)
        self.x_mlp = RefinerMLP(hidden, ffn)
        self.x_adamod = AdaLN(hidden)
        if avatar:
            self.a_mlp = RefinerMLP(hidden, ffn)
            self.a_adamod = AdaLN(hidden)

    def precompute_adaln(self, embeddings):
        values = torch.stack([modulation_buffer(self.x_adamod, time) for time in embeddings])
        self.register_buffer("x_modulation", values, persistent=False)
        if hasattr(self, "a_adamod"):
            self.register_buffer("a_modulation", modulation_buffer(self.a_adamod, embeddings[0]), persistent=False)

    def forward(self, video, audio, selector, video_rope, audio_rope):
        if isinstance(selector, int):
            scale, gate, mlp_scale, mlp_gate = self.x_modulation[selector].unbind(0)
        else:
            scale, gate, mlp_scale, mlp_gate = self.x_modulation[selector].unbind(1)
        video_input = refiner_affine(video, scale)
        audio_input = None
        audio_modulation = None
        if audio is not None:
            audio_modulation = self.a_modulation
            audio_input = refiner_affine(audio, audio_modulation[0])
        attended_video, attended_audio = self.self_attention(video_input, audio_input, video_rope, audio_rope)
        video = refiner_affine(attended_video, gate, video)
        video = refiner_affine(self.x_mlp(refiner_affine(video, mlp_scale)), mlp_gate, video)
        if audio is not None:
            audio_scale, audio_gate, audio_mlp_scale, audio_mlp_gate = audio_modulation
            audio = refiner_affine(attended_audio, audio_gate, audio)
            audio = refiner_affine(self.a_mlp(refiner_affine(audio, audio_mlp_scale)), audio_mlp_gate, audio)
        return video, audio


class UpscaleBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)

    def forward(self, hidden):
        hidden = F.silu(self.norm1(self.conv1(hidden)))
        return F.silu(hidden + self.norm2(self.conv2(hidden)))


class SpatialUpsampler(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4 * channels, 3, padding=1)

    def forward(self, hidden):
        return F.pixel_shuffle(self.conv(hidden), 2)


class LatentUpscaler(nn.Module):
    def __init__(self, in_channels, channels, blocks):
        super().__init__()
        self.initial_conv = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, channels)
        self.res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.upsampler = SpatialUpsampler(channels)
        self.post_upsample_res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.final_conv = nn.Conv3d(channels, in_channels, 3, padding=1)

    def forward(self, hidden):
        batch, _, frames, _, _ = hidden.shape
        residual = hidden
        hidden = F.silu(self.initial_norm(self.initial_conv(hidden)))
        for block in self.res_blocks:
            hidden = block(hidden)
        hidden = self.upsampler(hidden.transpose(1, 2).flatten(0, 1))
        hidden = hidden.unflatten(0, (batch, frames)).transpose(1, 2)
        for block in self.post_upsample_res_blocks:
            hidden = block(hidden)
        skip = F.interpolate(
            residual.transpose(1, 2).flatten(0, 1), size=hidden.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.final_conv(hidden) + skip.unflatten(0, (batch, frames)).transpose(1, 2)


class ViduS3DenseRefiner(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.avatar = config.task == "avatar"
        hidden = config.hidden_size
        self.heads = config.num_attention_heads
        self.head_dim = hidden // self.heads
        self.rope_interpolate_factor = config.rope_interpolate_factor if self.avatar else 1.0
        channels = config.video_channels
        dac_channels = config.dac_channels if self.avatar else 0
        self.patch_embed = nn.Sequential(nn.Linear(channels, hidden), RMSNorm(hidden, eps=1e-6))
        self.a_embed = nn.Sequential(nn.Linear(dac_channels, hidden), RMSNorm(hidden, eps=1e-6)) if self.avatar else None
        self.timestep_embed = TimestepEmbedding(hidden)
        self.vidu_blocks = nn.ModuleList(
            RefinerBlock(hidden, self.heads, config.ffn_hidden_size, self.avatar) for _ in range(config.num_layers)
        )
        self.final_layer = FinalLayer(hidden, channels)
        self.upscaler = LatentUpscaler(channels, config.upscaler_channels, config.upscaler_blocks).float()
        self.precompute()
        self.reset()

    def precompute(self):
        with torch.no_grad():
            embeddings = tuple(self.timestep_embed(torch.tensor([time])) for time in (0.0, 0.5))
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)

    def reset(self):
        self.previous_lr = None
        self.dac_tail = None
        self.next_start = 0

    def positions(self, frames, height, width, audio_length):
        selector = (torch.arange(frames) >= (1 if self.avatar else frames - 1)).repeat_interleave(height * width).long()
        video_phases = video_rotary(((frames, height, width),), 0, self.head_dim, mode="exp")
        audio_phases = None
        if self.avatar:
            audio_phases = temporal_rotary(
                0, audio_length, self.head_dim // 4, mode="exp", interpolation=self.rope_interpolate_factor
            )
        return selector, video_phases, audio_phases

    def velocity(self, state, audio_ref=None):
        _, channels, frames, height, width = state.shape
        selector, video_phases, audio_phases = self.positions(
            frames, height, width, 0 if audio_ref is None else audio_ref.shape[-1]
        )
        video = state.permute(2, 3, 4, 0, 1).reshape(frames * height * width, channels)
        video = self.patch_embed(video)
        audio = None
        if audio_ref is not None:
            audio = self.a_embed(audio_ref.permute(2, 0, 1).reshape(-1, audio_ref.shape[1]))
        for block in self.vidu_blocks:
            video, audio = block(video, audio, selector, video_phases, audio_phases)
        output = self.final_layer(video, selector)
        return output.reshape(frames, height, width, channels).permute(3, 0, 1, 2).unsqueeze(0)

    def refine(self, video_latent, audio_ref=None, reference_latent=None, seed=0, latent_start=0):
        first = self.previous_lr is None
        if latent_start != self.next_start:
            raise ValueError(f"Expected latent_start={self.next_start}, got {latent_start!r}")
        frames = video_latent.shape[2]
        prefix = int(self.avatar or not first)
        dac_tail = None if audio_ref is None else self.dac_tail
        audio = audio_ref
        if audio_ref is not None and dac_tail is not None:
            audio = torch.cat((dac_tail, audio_ref), dim=-1)
        window = video_latent if first else torch.cat((self.previous_lr, video_latent), dim=2)
        with torch.no_grad():
            state = self.upscaler(window)
            if reference_latent is not None:
                state[:, :, :1] = reference_latent
            new = state[:, :, prefix:]
            first_new = latent_start + int(self.avatar and first)
            for offset in range(new.shape[2]):
                key = f"astra-windowed-refiner-v1:{seed}:{first_new + offset}".encode("ascii")
                noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
                generator = torch.Generator().manual_seed(noise_seed)
                frame = new[0, :, offset]
                noise = torch.randn(frame.shape, generator=generator, dtype=torch.float32)
                frame.copy_(0.5 * frame + 0.5 * noise)
            velocity = self.velocity(state, audio)
            new.sub_(0.5 * velocity[:, :, prefix:])
        self.previous_lr = video_latent[:, :, -1:].clone()
        self.dac_tail = None if audio_ref is None else audio_ref[..., -2:].clone()
        self.next_start = latent_start + frames
        return state if (self.avatar and first) else new
