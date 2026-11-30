"""Qwen3-TTS-12Hz talker: the DualAR transformer that emits codec tokens.

28-layer decoder over codec/text embeddings (3-stream M-RoPE, GQA 16/8,
q/k head norm), plus a 5-layer code predictor whose 15 grouped heads
autoregressively expand the first codebook into the full 16-stream codes
consumed by the codec decoder.
"""

import torch
from torch import nn
from torch.nn import functional as F
from functools import partial

from nnm.layers.attention import RotarySelfAttention
from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE, rotary_inv_freq
from nnm.pretrained import PretrainedModel


class MRRotary(nn.Module):
    """Three-stream multimodal RoPE: stream assignment follows the reference's
    interleaved scheme — pair p uses temporal (p%3==0), height (p%3==1, p<60)
    or width (p%3==2, p<60); the last 4 pairs stay temporal. The assembled half
    is duplicated to the full head dim, so the rotation is NeoX half-split."""

    def __init__(self, head_dim, theta, mrope_section):
        super().__init__()
        self.section = mrope_section
        self.register_buffer("inv_freq", rotary_inv_freq(head_dim, theta), persistent=False)

    def forward(self, position_ids):
        """position_ids: [3, batch, seq] -> (cos, sin) [batch, seq, head_dim]."""
        pairs = self.inv_freq.shape[0]
        angles = torch.stack(
            [stream.reshape(-1)[..., None].float() * self.inv_freq for stream in position_ids], dim=0
        )  # [3, batch*seq, pairs]
        assembled = angles[0].clone()
        modality = len(self.section)
        for i, size in enumerate(self.section[1:], 1):
            start, end = i, size * modality
            assembled[..., start:end:modality] = angles[i][..., start:end:modality]
        cos = assembled.cos()
        sin = assembled.sin()
        cos = torch.cat([cos, cos], dim=-1).reshape(*position_ids.shape[1:], -1)
        sin = torch.cat([sin, sin], dim=-1).reshape(*position_ids.shape[1:], -1)
        return cos, sin


class TalkerAttention(RotarySelfAttention):
    def __init__(self, config):
        super().__init__(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            qkv_bias=config.attention_bias,
            o_bias=config.attention_bias,
            qk_norm=True,
            norm_layer=partial(RMSNorm, eps=config.rms_norm_eps),
        )


class TalkerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = TalkerAttention(config)
        self.mlp = GatedMLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden, rotary_embeddings):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), rotary_embeddings=rotary_embeddings)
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

    def forward(self, inputs_embeds, position_ids):
        cos, sin = self.rotary(position_ids)
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, (cos, sin))
        return self.norm(hidden)


class PredictorAttention(RotarySelfAttention):
    def __init__(self, config):
        super().__init__(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            qkv_bias=config.attention_bias,
            o_bias=config.attention_bias,
            qk_norm=True,
            norm_layer=partial(RMSNorm, eps=config.rms_norm_eps),
        )


class PredictorLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = PredictorAttention(config)
        self.mlp = GatedMLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden, rotary_embeddings):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), rotary_embeddings=rotary_embeddings)
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class CodePredictorModel(nn.Module):
    def __init__(self, config, embedding_dim):
        super().__init__()
        self.layers = nn.ModuleList([PredictorLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.codec_embedding = nn.ModuleList(
            [nn.Embedding(config.vocab_size, embedding_dim) for _ in range(config.num_code_groups - 1)]
        )
        self.rotary = RoPE(rotary_inv_freq(config.head_dim, config.rope_theta))

    def forward(self, inputs_embeds, position_ids):
        cos, sin = self.rotary(position_ids)
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, (cos, sin))
        return self.norm(hidden)


class CodePredictor(nn.Module):
    def __init__(self, config, talker_config):
        super().__init__()
        self.model = CodePredictorModel(config, talker_config.hidden_size)
        self.lm_head = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.vocab_size, bias=False) for _ in range(config.num_code_groups - 1)]
        )
        if config.hidden_size != talker_config.hidden_size:
            self.small_to_mtp_projection = nn.Linear(talker_config.hidden_size, config.hidden_size, bias=True)
        else:
            self.small_to_mtp_projection = nn.Identity()

    def forward_finetune(self, inputs_embeds, position_ids):
        """inputs_embeds: [batch, 1 + 15 groups, hidden] -> [batch, 15, vocab]."""
        hidden = self.small_to_mtp_projection(inputs_embeds)
        hidden = self.model(hidden, position_ids)
        return torch.stack([head(hidden[:, i]) for i, head in enumerate(self.lm_head)], dim=1)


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

    def forward(self, inputs_embeds, position_ids):
        return self.codec_head(self.model(inputs_embeds, position_ids))
