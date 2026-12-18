import torch
from torch import nn

from nnm.layers.norm import RMSNorm
from nnm.models.vidu.layers import (
    AdaLN,
    FinalLayer,
    GatedMLP,
    TimestepEmbedding,
    modulation_buffer,
    scaled_attention,
    split_qkv,
)
from nnm.models.vidu.rotary import apply_rotary
from nnm.pretrained import PretrainedModel


class CaptionEmbedding(nn.Module):
    def __init__(self, text_dim, hidden, caption_length):
        super().__init__()
        self.register_buffer("y_embedding", torch.empty(caption_length, text_dim))
        self.y_proj = nn.Linear(text_dim, hidden)

    def forward(self, prompt):
        return self.y_proj(prompt)


class DenseAttention(nn.Module):
    def __init__(self, hidden, heads, avatar, last, reference_embeddings=0):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.x_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.a_qkv = nn.Linear(hidden, 3 * hidden, bias=False) if avatar else None
        self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        self.k_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        self.a_q_layernorm = RMSNorm(self.head_dim, eps=1e-6) if avatar else None
        self.a_k_layernorm = RMSNorm(self.head_dim, eps=1e-6) if avatar else None
        self.c_q_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        self.c_k_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        self.x_proj = nn.Linear(hidden, hidden, bias=False)
        self.a_proj = nn.Linear(hidden, hidden, bias=False) if avatar else None
        self.c_proj = None if last else nn.Linear(hidden, hidden, bias=False)
        self.r_embed = nn.Embedding(reference_embeddings, self.head_dim) if reference_embeddings else None

    def prepare_conditions(self, caption, audio, reference, history, audio_rope, history_rope, reference_rope, reference_ids):
        cq, ck, cv = split_qkv(self.c_qkv(caption), self.heads, self.head_dim)
        cq, ck, cv = self.c_q_layernorm(cq), self.c_k_layernorm(ck), cv.contiguous()
        caption_out = None
        if self.c_proj is not None:
            caption_out = self.c_proj(scaled_attention(cq, ck, cv))
        raw_audio = None
        audio_out = None
        if audio is not None:
            aq, ak, av = split_qkv(self.a_qkv(audio), self.heads, self.head_dim)
            aq, ak, av = self.a_q_layernorm(aq), self.a_k_layernorm(ak), av.contiguous()
            raw_audio = (ak, av)
            keys = [apply_rotary(ak, audio_rope), ck]
            values = [av, cv]
            if history:
                hk = torch.cat([part[0] for part in history])
                hv = torch.cat([part[1] for part in history])
                keys.insert(0, apply_rotary(hk, history_rope))
                values.insert(0, hv)
            audio_out = self.a_proj(scaled_attention(apply_rotary(aq, audio_rope), keys, values))
        reference_out, reference_kv = None, None
        if reference is not None:
            rq, rk, rv = split_qkv(self.x_qkv(reference), self.heads, self.head_dim)
            rq = apply_rotary(self.q_layernorm(rq), reference_rope)
            rk = apply_rotary(self.k_layernorm(rk), reference_rope)
            if self.r_embed is not None:
                identity = self.r_embed(reference_ids).unsqueeze(1)
                rq, rk = rq + identity, rk + identity
            reference_kv = (rk, rv.contiguous())
            reference_out = self.x_proj(scaled_attention(rq, rk, rv))
        return caption_out, audio_out, reference_out, (reference_kv, (ck, cv), raw_audio)

    def forward(self, video, conditions, history, video_rope, history_rope):
        q, k, v = split_qkv(self.x_qkv(video), self.heads, self.head_dim)
        q, k, v = self.q_layernorm(q), self.k_layernorm(k), v.contiguous()
        current = (k, v)
        q, k = apply_rotary(q, video_rope), apply_rotary(k, video_rope)
        if self.r_embed is not None:
            identity = self.r_embed.weight[0]
            q, k = q + identity, k + identity
        keys, values = [], []
        reference_kv, caption_kv, raw_audio = conditions
        if reference_kv is not None:
            keys.append(reference_kv[0])
            values.append(reference_kv[1])
        if history:
            hk = torch.cat([part[0] for part in history])
            hv = torch.cat([part[1] for part in history])
            hk = apply_rotary(hk, history_rope)
            if self.r_embed is not None:
                hk = hk + self.r_embed.weight[0]
            keys.append(hk)
            values.append(hv)
        keys.extend((k, caption_kv[0]))
        values.extend((v, caption_kv[1]))
        if raw_audio is not None and self.a_qkv is not None:
            keys.append(raw_audio[0])
            values.append(raw_audio[1])
        return self.x_proj(scaled_attention(q, keys, values)), current


class DenseBlock(nn.Module):
    def __init__(self, hidden, heads, ffn, avatar, last, reference_embeddings=0):
        super().__init__()
        self.avatar = avatar
        self.self_attention = DenseAttention(hidden, heads, avatar, last, reference_embeddings)
        self.x_adamod = AdaLN(hidden)
        self.a_adamod = AdaLN(hidden) if avatar else None
        self.c_adamod = AdaLN(hidden)
        self.x_mlp = GatedMLP(hidden, ffn)
        self.a_mlp = GatedMLP(hidden, ffn) if avatar else None
        self.c_mlp = None if last else GatedMLP(hidden, ffn)
        self.norm = RMSNorm(hidden, eps=1e-6, affine=False)

    def precompute_adaln(self, embeddings):
        modulation = torch.stack([modulation_buffer(self.x_adamod, time) for time in embeddings])
        self.register_buffer("x_modulation", modulation, persistent=False)
        if self.avatar:
            self.register_buffer("a_modulation", modulation_buffer(self.a_adamod, embeddings[0]), persistent=False)
        self.register_buffer("c_modulation", modulation_buffer(self.c_adamod, embeddings[0]), persistent=False)

    def forward(self, video, step, conditions, history, video_rope, history_rope, caption=None, audio=None):
        scale, gate, mlp_scale, mlp_gate = self.x_modulation[step].unbind(0)
        attended, kv = self.self_attention(self.norm(video) * scale, conditions, history, video_rope, history_rope)
        video = video + self.norm(attended) * gate
        return video + self.norm(self.x_mlp(self.norm(video) * mlp_scale)) * mlp_gate, kv


class ViduS3AvatarMini(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.hidden = hidden
        self.heads = config.num_attention_heads
        self.timesteps = tuple(config.timesteps)
        self.chunk_frames = config.chunk_frames
        self.sink_chunks = 1 + (config.sink_frame_num - 1) // self.chunk_frames
        self.window_chunks = (config.kv_cache_max_frames - config.sink_frame_num) // self.chunk_frames
        self.patch_embed = nn.Sequential(nn.Linear(config.video_channels, hidden), RMSNorm(hidden, eps=1e-6))
        self.a_embed = nn.Sequential(nn.Linear(config.dac_channels + config.speech_channels, hidden), RMSNorm(hidden, eps=1e-6))
        self.c_embed = CaptionEmbedding(config.text_dim, hidden, config.caption_length)
        self.timestep_embed = TimestepEmbedding(hidden)
        self.vidu_blocks = nn.ModuleList(
            DenseBlock(
                hidden, self.heads, config.ffn_hidden_size, True, index == config.num_layers - 1, config.reference_embeddings
            )
            for index in range(config.num_layers)
        )
        self.final_layer = FinalLayer(hidden, config.video_channels)
        self.precompute()

    def precompute(self):
        with torch.no_grad():
            embeddings = tuple(self.timestep_embed(torch.tensor([time], dtype=torch.float32)) for time in self.timesteps)
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)

    def prepare_conditions(self, caption, audio, reference, history, audio_rope, history_rope, reference_rope, reference_ids):
        caption = self.c_embed(caption)
        audio = self.a_embed(audio) if audio is not None else None
        reference = self.patch_embed(reference) if reference is not None else None
        outputs = []
        conditions = []
        new_audio = []
        for block in self.vidu_blocks:
            caption_out, audio_out, reference_out, condition = block.self_attention.prepare_conditions(
                block.norm(caption) * block.c_modulation[0],
                None if audio is None else block.norm(audio) * block.a_modulation[0],
                None if reference is None else reference,
                history,
                audio_rope,
                history_rope,
                reference_rope,
                reference_ids,
            )
            conditions.append(condition)
            outputs.append((caption_out, audio_out, reference_out))
            new_audio.append(condition[2])
        return outputs, conditions, new_audio

    def forward(self, video, step, conditions, history, video_rope, history_rope):
        video = self.patch_embed(video)
        kv = None
        for index, block in enumerate(self.vidu_blocks):
            video, kv = block(video, step, conditions[index], history, video_rope, history_rope)
        return self.final_layer(video, step), kv
