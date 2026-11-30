"""Qwen3-TTS-12Hz talker: the DualAR transformer that emits codec tokens.

28-layer decoder over codec/text embeddings (3-stream M-RoPE, GQA 16/8,
interleaved head-wise rotation), plus a 5-layer code predictor whose 15
grouped heads autoregressively expand the first codebook into the full
16-stream codes consumed by the codec decoder.
"""

import torch
from torch import nn
from torch.nn import functional as F

from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE, rotary_inv_freq
from nnm.pretrained import PretrainedModel


def _pairwise_rope(x, cos, sin):
    """Interleaved (GPT-J style) rotation; cos/sin cover the rotary dim."""
    cos_full = torch.repeat_interleave(cos, 2, dim=-1)
    sin_full = torch.repeat_interleave(sin, 2, dim=-1)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * cos_full + rotated * sin_full


class MRRotary(nn.Module):
    """Three-stream multimodal RoPE: rotary-dim sections [t, h, w] follow
    their own position stream (Qwen2.5-Omni style)."""

    def __init__(self, head_dim, theta, mrope_section):
        super().__init__()
        self.section = mrope_section
        self.rope = RoPE(rotary_inv_freq(head_dim // 2, theta))

    def forward(self, position_ids):
        """position_ids: [3, batch, seq] -> (cos, sin) [batch, seq, rotary_dim]."""
        cos, sin = [], []
        for stream in position_ids:
            c, s = self.rope(stream.reshape(-1))
            cos.append(c.reshape(*stream.shape, -1))
            sin.append(s.reshape(*stream.shape, -1))
        bounds, start = [], 0
        for size in self.section:
            bounds.append((start, start + size))
            start += size
        cos = torch.cat([c[..., a:b] for c, (a, b) in zip(cos, bounds)], dim=-1)
        sin = torch.cat([s[..., a:b] for s, (a, b) in zip(sin, bounds)], dim=-1)
        return cos, sin


class TalkerAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.scale = config.head_dim**-0.5
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)

    def forward(self, hidden, rotary_embeddings, attn_mask=None):
        batch, seq_len, _ = hidden.shape
        q = self.q_norm(self.q_proj(hidden).view(batch, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden).view(batch, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = rotary_embeddings
        q, k = _pairwise_rope(q, cos, sin), _pairwise_rope(k, cos, sin)
        k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        scores = torch.matmul(q * self.scale, k.transpose(-1, -2))
        if attn_mask is not None:
            scores = scores + attn_mask
        weights = F.softmax(scores, dim=-1).to(v.dtype)
        out = torch.matmul(weights, v).transpose(1, 2).reshape(batch, seq_len, -1)
        return self.o_proj(out)


class TalkerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = TalkerAttention(config)
        self.mlp = GatedMLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden, rotary_embeddings, attn_mask=None):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), rotary_embeddings, attn_mask)
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class TalkerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([TalkerLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.codec_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.text_embedding = nn.Embedding(config.text_vocab_size, config.text_hidden_size)
        self.rotary = MRRotary(config.head_dim, config.rope_theta, config.rope_scaling["mrope_section"])

    def forward(self, inputs_embeds, position_ids, attn_mask=None):
        cos, sin = self.rotary(position_ids)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # broadcast over heads
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, (cos, sin), attn_mask)
        return self.norm(hidden)


class CodePredictorLayer(TalkerLayer):
    pass


class CodePredictorModel(nn.Module):
    def __init__(self, config, embedding_dim):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([CodePredictorLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.codec_embedding = nn.ModuleList(
            [nn.Embedding(config.vocab_size, embedding_dim) for _ in range(config.num_code_groups - 1)]
        )
        self.rotary = RoPE(rotary_inv_freq(config.head_dim // 2, config.rope_theta))

    def forward(self, inputs_embeds, position_ids):
        cos, sin = self.rotary(position_ids)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, (cos, sin))
        return self.norm(hidden)


class CodePredictor(nn.Module):
    def __init__(self, config, talker_config):
        super().__init__()
        self.config = config
        self.model = CodePredictorModel(config, talker_config.hidden_size)
        self.lm_head = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.vocab_size, bias=False) for _ in range(config.num_code_groups - 1)]
        )
        if config.hidden_size != talker_config.hidden_size:
            self.small_to_mtp_projection = nn.Linear(talker_config.hidden_size, config.hidden_size, bias=True)
        else:
            self.small_to_mtp_projection = nn.Identity()

    def forward_finetune(self, inputs_embeds, position_ids):
        """inputs_embeds: [batch, 1 + 15 groups, hidden] -> per-group logits."""
        hidden = self.small_to_mtp_projection(inputs_embeds)
        hidden = self.model(hidden, position_ids)
        return [head(hidden[:, i]) for i, head in enumerate(self.lm_head)]


class TalkerTextProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.text_hidden_size, config.text_hidden_size, bias=True)
        self.linear_fc2 = nn.Linear(config.text_hidden_size, config.hidden_size, bias=True)
        self.act_fn = F.silu

    def forward(self, hidden):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden)))


class Qwen3TTSTalker(PretrainedModel):
    module_name = "qwen3_tts_talker"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = TalkerModel(config)
        self.text_projection = TalkerTextProjection(config)
        self.codec_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.code_predictor = CodePredictor(config.code_predictor_config, config)

    def embed_text(self, text_ids):
        return self.text_projection(self.model.text_embedding(text_ids))

    def forward(self, inputs_embeds, position_ids, attn_mask=None):
        return self.codec_head(self.model(inputs_embeds, position_ids, attn_mask))
