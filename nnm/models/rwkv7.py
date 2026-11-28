import torch
from torch import nn

from nnm.layers.rwkv import Rwkv7ChannelMix, Rwkv7TimeMix
from nnm.pretrained import PretrainedModel


class Rwkv7Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        eps, bias = config.norm_eps, config.norm_bias
        if layer_idx == 0:
            self.ln0 = nn.LayerNorm(config.hidden_size, eps=eps, bias=bias)
        self.ln1 = nn.LayerNorm(config.hidden_size, eps=eps, bias=bias)
        self.ln2 = nn.LayerNorm(config.hidden_size, eps=eps, bias=bias)
        self.att = Rwkv7TimeMix(config, layer_idx)
        self.ffn = Rwkv7ChannelMix(config)

    def forward(self, hidden, v_first, state=None):
        if hasattr(self, "ln0"):
            hidden = self.ln0(hidden)

        att_shift = None if state is None else state.x_prev_att
        ffn_shift = None if state is None else state.x_prev_ffn
        wkv_state = None if state is None else state.wkv_state

        attn_out, v_first, att_shift, wkv_state = self.att(self.ln1(hidden), v_first, att_shift, wkv_state)
        hidden = hidden + attn_out

        ffn_out, ffn_shift = self.ffn(self.ln2(hidden), ffn_shift)
        hidden = hidden + ffn_out

        if state is not None:
            state.update(att_shift, ffn_shift, wkv_state)
        return hidden, v_first


class Rwkv7Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList([Rwkv7Block(config, index) for index in range(config.num_hidden_layers)])
        self.ln_out = nn.LayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.norm_bias)
        config.layer_types = ["rwkv"] * config.num_hidden_layers

    def forward(self, input_ids, cache=None):
        hidden = self.embed_tokens(input_ids)
        v_first = None if cache is None else cache.shared.get("v_first")
        for index, block in enumerate(self.blocks):
            hidden, v_first = block(hidden, v_first, None if cache is None else cache[index])
        if cache is not None:
            cache.shared["v_first"] = v_first
        return self.ln_out(hidden)


class Rwkv7LM(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tie_word_embeddings = config.tie_word_embeddings
        self.backbone = Rwkv7Model(config)
        self.lm_head = None if self.tie_word_embeddings else nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, cache=None):
        hidden = self.backbone(input_ids, cache=cache)
        if self.lm_head is not None:
            return self.lm_head(hidden)
        return torch.matmul(hidden, self.backbone.embed_tokens.weight.t())
