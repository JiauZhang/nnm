import torch
from torch import nn

from nnm.layers.attention import RotarySelfAttention
from nnm.layers.mamba import Mamba2Mixer
from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE, rotary_inv_freq


class FalconH1DecoderLayer(nn.Module):
    """Mamba and attention run in parallel on the same normalized input.

    A parallel block has two stateful operators, so it owns two cache entries:
    ``state`` is a :class:`nnm.cache.MambaState`, ``cache`` is the attention KV.
    """

    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mamba = Mamba2Mixer(config)
        self.self_attn = RotarySelfAttention(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
        self.pre_ff_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward = GatedMLP(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)

    def forward(self, hidden, rotary_embeddings=None, attn_mask=None, state=None, cache=None):
        residual = hidden
        normalized = self.input_layernorm(hidden)
        mamba_out = self.mamba(normalized, attn_mask=attn_mask, state=state)
        attn_out = self.self_attn(normalized, rotary_embeddings=rotary_embeddings, attn_mask=attn_mask, cache=cache)
        hidden = residual + (mamba_out + attn_out)
        residual = hidden
        hidden = self.feed_forward(self.pre_ff_layernorm(hidden))
        return residual + hidden


class FalconH1Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_encoder = RoPE(rotary_inv_freq(config.head_dim, config.rope_theta))
        self.layers = nn.ModuleList([FalconH1DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.final_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embedding_multiplier = config.embedding_multiplier
        config.layer_types = ["mamba", "full_attention"] * config.num_hidden_layers

    def forward(self, inputs_embeds, attn_mask=None, position_ids=None, cache=None):
        inputs_embeds = inputs_embeds * self.embedding_multiplier
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(start, start + inputs_embeds.shape[1], device=inputs_embeds.device)
        rotary_embeddings = self.position_encoder(position_ids)
        for index, layer in enumerate(self.layers):
            state = None if cache is None else cache[2 * index]
            layer_cache = None if cache is None else cache[2 * index + 1]
            inputs_embeds = layer(
                inputs_embeds,
                rotary_embeddings=rotary_embeddings,
                attn_mask=attn_mask,
                state=state,
                cache=layer_cache,
            )
        return self.final_layernorm(inputs_embeds)
