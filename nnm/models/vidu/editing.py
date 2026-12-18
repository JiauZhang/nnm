from typing import NamedTuple

import torch
from torch import nn

from nnm.layers.norm import RMSNorm
from nnm.models.vidu.avatar import CaptionEmbedding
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


class KV(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor


class EditingConditions(NamedTuple):
    reference: KV
    caption: KV


class EditingPositions(NamedTuple):
    video: object
    window_video: object
    source_segment: object
    sink_chunks: int


class EditingAttention(nn.Module):
    def __init__(self, hidden, heads, last):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.x_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        self.k_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        self.c_q_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        self.c_k_layernorm = RMSNorm(self.head_dim, eps=1e-6)
        self.x_proj = nn.Linear(hidden, hidden, bias=False)
        self.c_proj = None if last else nn.Linear(hidden, hidden, bias=False)

    def prefill_editing(self, reference, caption, reference_rope, reference_segment):
        rq, rk, rv = split_qkv(self.x_qkv(reference), self.heads, self.head_dim)
        rq = apply_rotary(self.q_layernorm(rq), reference_rope)
        rk = apply_rotary(self.k_layernorm(rk), reference_rope)
        rq = apply_rotary(rq, reference_segment)
        rk = apply_rotary(rk, reference_segment)
        rv = rv.contiguous()
        cq, ck, cv = split_qkv(self.c_qkv(caption), self.heads, self.head_dim)
        cq, ck, cv = self.c_q_layernorm(cq), self.c_k_layernorm(ck), cv.contiguous()
        reference_out = self.x_proj(scaled_attention(rq, [rk, ck], [rv, cv]))
        caption_out = None
        if self.c_proj is not None:
            caption_out = self.c_proj(scaled_attention(cq, [ck], [cv]))
        return reference_out, caption_out, EditingConditions(KV(rk, rv), KV(ck, cv))

    @staticmethod
    def history_parts(history, positions):
        keys = [part.key for part in history[: positions.sink_chunks]]
        values = [part.value for part in history[: positions.sink_chunks]]
        window = history[positions.sink_chunks :]
        if window:
            keys.append(apply_rotary(torch.cat([part.key for part in window]), positions.window_video))
            values.append(torch.cat([part.value for part in window]))
        return keys, values

    def forward_editing(self, target, source, conditions, history, positions, cache_sink):
        xq, xk, xv = split_qkv(self.x_qkv(target), self.heads, self.head_dim)
        xq, xk, xv = self.q_layernorm(xq), self.k_layernorm(xk), xv.contiguous()
        raw_video = KV(xk, xv)
        xq = apply_rotary(xq, positions.video)
        xk = apply_rotary(xk, positions.video)
        nq, nk, nv = split_qkv(self.x_qkv(source), self.heads, self.head_dim)
        nq = apply_rotary(self.q_layernorm(nq), positions.video)
        nk = apply_rotary(self.k_layernorm(nk), positions.video)
        nq = apply_rotary(nq, positions.source_segment)
        nk = apply_rotary(nk, positions.source_segment)
        nv = nv.contiguous()
        keys, values = self.history_parts(history, positions)
        keys.extend((conditions.reference.key, conditions.caption.key, xk, nk))
        values.extend((conditions.reference.value, conditions.caption.value, xv, nv))
        target_out = self.x_proj(scaled_attention(xq, keys, values))
        source_out = self.x_proj(scaled_attention(nq, [nk], [nv]))
        current = KV(xk, xv) if cache_sink else raw_video
        return target_out, source_out, current


class EditingBlock(nn.Module):
    def __init__(self, hidden, heads, ffn, last):
        super().__init__()
        self.self_attention = EditingAttention(hidden, heads, last)
        self.x_adamod = AdaLN(hidden)
        self.c_adamod = AdaLN(hidden)
        self.x_mlp = GatedMLP(hidden, ffn)
        self.c_mlp = None if last else GatedMLP(hidden, ffn)
        self.norm = RMSNorm(hidden, eps=1e-6, affine=False)

    def precompute_adaln(self, embeddings):
        modulation = torch.stack([modulation_buffer(self.x_adamod, time) for time in embeddings])
        self.register_buffer("x_modulation", modulation, persistent=False)
        self.register_buffer("c_modulation", modulation_buffer(self.c_adamod, embeddings[0]), persistent=False)

    def prefill_editing(self, reference, caption, reference_rope, reference_segment):
        rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        rx, cx, conditions = self.self_attention.prefill_editing(
            self.norm(reference) * rs, self.norm(caption) * cs, reference_rope, reference_segment
        )
        reference = reference + self.norm(rx) * rg
        reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        if self.c_mlp is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return reference, caption, conditions

    def forward_editing(self, target, source, step, conditions, history, positions, cache_sink):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        ns, ng, nms, nmg = self.x_modulation[0].unbind(0)
        vx, nx, video_kv = self.self_attention.forward_editing(
            self.norm(target) * xs, self.norm(source) * ns, conditions, history, positions, cache_sink
        )
        target = target + self.norm(vx) * xg
        source = source + self.norm(nx) * ng
        target_in, source_in = self.norm(target) * xms, self.norm(source) * nms
        target_out, source_out = self.x_mlp(torch.cat((target_in, source_in))).split((len(target), len(source)))
        target = target + self.norm(target_out) * xmg
        source = source + self.norm(source_out) * nmg
        return target, source, video_kv


class ViduS3EditingMini(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.hidden = hidden
        self.heads = config.num_attention_heads
        self.timesteps = tuple(config.get("timesteps", (0.0, 0.75, 1.0)))
        self.chunk_frames = config.get("chunk_frames", 1)
        sink_frame_num = config.get("sink_frame_num", 1)
        kv_cache_max_frames = config.get("kv_cache_max_frames", 7)
        self.sink_chunks = 1 + (sink_frame_num - 1) // self.chunk_frames
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // self.chunk_frames
        self.patch_embed = nn.Sequential(nn.Linear(config.video_channels, hidden), RMSNorm(hidden, eps=1e-6))
        self.c_embed = CaptionEmbedding(config.text_dim, hidden, config.caption_length)
        self.timestep_embed = TimestepEmbedding(hidden)
        self.vidu_blocks = nn.ModuleList(
            EditingBlock(hidden, self.heads, config.ffn_hidden_size, index == config.num_layers - 1)
            for index in range(config.num_layers)
        )
        self.final_layer = FinalLayer(hidden, config.video_channels)
        self.conditions = None
        self.precompute()

    def precompute(self):
        with torch.no_grad():
            embeddings = tuple(self.timestep_embed(torch.tensor([time], dtype=torch.float32)) for time in self.timesteps)
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)

    def prefill_references(self, references, caption, reference_rope, reference_segment):
        reference = self.patch_embed(torch.cat(references, dim=0))
        caption = self.c_embed(caption)
        conditions = []
        for block in self.vidu_blocks:
            reference, caption, condition = block.prefill_editing(reference, caption, reference_rope, reference_segment)
            conditions.append(condition)
        self.conditions = tuple(conditions)
        return reference

    def editing_step(self, target, source, step, history, positions, cache_sink):
        target = self.patch_embed(target)
        source = self.patch_embed(source)
        saved = []
        for index, block in enumerate(self.vidu_blocks):
            target, source, video_kv = block.forward_editing(
                target, source, step, self.conditions[index], [part[index] for part in history], positions, cache_sink
            )
            saved.append(video_kv)
        return self.final_layer(target, step), saved

    def denoise(self, target, source, history, positions, cache_sink):
        for step in range(len(self.timesteps) - 1, 0, -1):
            start, end = self.timesteps[step - 1], self.timesteps[step]
            velocity, current = self.editing_step(target, source, step, history, positions, cache_sink=cache_sink)
            target = target + velocity * (start - end)
        return target, current
