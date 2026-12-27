import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.activation import get_activation
from nnm.layers.attention import RotarySelfAttention
from nnm.layers.attention_mask import make_causal_mask
from nnm.layers.norm import RMSNorm
from nnm.models.gemma4.common import apply_native_rope, kv_sharing_modes, layer_geometry, layer_types, text_rope
from nnm.pretrained import PretrainedModel


class Gemma4TextScaledWordEmbedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, embed_scale=1.0):
        super().__init__(num_embeddings, embedding_dim, padding_idx)
        self.register_buffer("embed_scale", torch.tensor(embed_scale), persistent=False)

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)


class Gemma4TextMLP(nn.Module):
    def __init__(self, config, layer_idx, modes):
        super().__init__()
        double_wide = config.use_double_wide_mlp and modes[layer_idx] == "reuse"
        intermediate_size = config.intermediate_size * (2 if double_wide else 1)
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.act_fn = get_activation(config.hidden_activation)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Gemma4TextAttention(RotarySelfAttention):
    def __init__(self, config, layer_idx, modes):
        kind = layer_types(config)[layer_idx]
        head_dim, kv_heads = layer_geometry(config, layer_idx, kind)
        eps = config.rms_norm_eps
        self.layer_type = kind
        self.sharing_mode = modes[layer_idx]
        self.is_kv_shared_layer = self.sharing_mode == "reuse"
        self.store_full_length_kv = self.sharing_mode == "store"
        super().__init__(
            config.hidden_size,
            config.num_attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            qkv_bias=config.attention_bias,
            o_bias=config.attention_bias,
            qk_norm=True,
            norm_layer=lambda dim: RMSNorm(dim, eps=eps),
            v_norm_layer=lambda dim: RMSNorm(dim, eps=eps, affine=False),
            sliding_window=config.sliding_window if kind == "sliding_attention" else None,
            causal=config.get("use_bidirectional_attention") != "all",
            scale=1.0,
            attention_dropout=config.attention_dropout,
        )

    def forward_heads(self, x, rotary_embeddings=None, cache=None, attn_mask=None, shared_kv_states=None, lengths=None):
        batch, seq_len = x.shape[:2]
        shape = (batch, seq_len, self.num_heads, self.head_dim)
        cos, sin = rotary_embeddings

        query = self.q_norm(self.q_proj(x).view(shape))
        query = apply_native_rope(query, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        if self.is_kv_shared_layer:
            key, value = shared_kv_states[self.layer_type]
        else:
            kv_shape = (batch, seq_len, self.num_kv_heads, self.head_dim)
            key = self.k_norm(self.k_proj(x).view(kv_shape))
            key = apply_native_rope(key, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            value = self.v_norm(self.v_proj(x).view(kv_shape)).transpose(1, 2)
            if cache is not None:
                key, value = cache.update(key, value)

        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = key, value

        return self.attend_heads(query, key, value, attn_mask=attn_mask, lengths=lengths)

    def forward(self, x, rotary_embeddings=None, cache=None, attn_mask=None, shared_kv_states=None, lengths=None):
        return self.o_proj(
            self.forward_heads(
                x,
                rotary_embeddings=rotary_embeddings,
                cache=cache,
                attn_mask=attn_mask,
                shared_kv_states=shared_kv_states,
                lengths=lengths,
            )
        )


class Gemma4TextExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = get_activation(config.hidden_activation)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current = F.linear(hidden_states[token_idx], self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current = F.linear(self.act_fn(current[0]) * current[1], self.down_proj[expert_idx])
            current = current * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
        return final_hidden_states


class Gemma4TextRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.scalar_root_size = self.hidden_size**-0.5
        self.norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps, affine=False)
        self.proj = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.scale = nn.Parameter(torch.ones(self.hidden_size))
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))
        self.top_k_experts = config.top_k_experts

    def forward(self, hidden_states):
        hidden_states = self.norm(hidden_states) * self.scale * self.scalar_root_size
        expert_scores = self.proj(hidden_states)
        probs = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(probs, k=self.top_k_experts, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
        return probs, top_k_weights, top_k_index


class Gemma4TextDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx, modes):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.self_attn = Gemma4TextAttention(config, layer_idx, modes)
        self.mlp = Gemma4TextMLP(config, layer_idx, modes)
        eps = config.rms_norm_eps
        self.input_layernorm = RMSNorm(self.hidden_size, eps=eps)
        self.post_attention_layernorm = RMSNorm(self.hidden_size, eps=eps)
        self.pre_feedforward_layernorm = RMSNorm(self.hidden_size, eps=eps)
        self.post_feedforward_layernorm = RMSNorm(self.hidden_size, eps=eps)
        self.register_buffer("layer_scalar", torch.ones(1))

        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if self.hidden_size_per_layer_input:
            self.act_fn = get_activation(config.hidden_activation)
            self.per_layer_input_gate = nn.Linear(self.hidden_size, self.hidden_size_per_layer_input, bias=False)
            self.per_layer_projection = nn.Linear(self.hidden_size_per_layer_input, self.hidden_size, bias=False)
            self.post_per_layer_input_norm = RMSNorm(self.hidden_size, eps=eps)

        self.enable_moe_block = config.enable_moe_block
        if self.enable_moe_block:
            self.router = Gemma4TextRouter(config)
            self.experts = Gemma4TextExperts(config)
            self.post_feedforward_layernorm_1 = RMSNorm(self.hidden_size, eps=eps)
            self.post_feedforward_layernorm_2 = RMSNorm(self.hidden_size, eps=eps)
            self.pre_feedforward_layernorm_2 = RMSNorm(self.hidden_size, eps=eps)

    def forward(
        self,
        hidden_states,
        per_layer_input=None,
        shared_kv_states=None,
        position_embeddings=None,
        attn_mask=None,
        cache=None,
        lengths=None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            rotary_embeddings=position_embeddings,
            cache=None if self.self_attn.is_kv_shared_layer else cache,
            attn_mask=attn_mask,
            shared_kv_states=shared_kv_states,
            lengths=lengths,
        )
        hidden_states = residual + self.post_attention_layernorm(hidden_states)

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)

        if self.enable_moe_block:
            hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)
            flat = residual.reshape(-1, residual.shape[-1])
            _, top_k_weights, top_k_index = self.router(flat)
            expert_in = self.pre_feedforward_layernorm_2(flat)
            expert_out = self.experts(expert_in, top_k_index, top_k_weights).reshape(residual.shape)
            hidden_states = hidden_states_1 + self.post_feedforward_layernorm_2(expert_out)

        hidden_states = residual + self.post_feedforward_layernorm(hidden_states)

        if self.hidden_size_per_layer_input:
            residual = hidden_states
            hidden_states = self.act_fn(self.per_layer_input_gate(hidden_states))
            hidden_states = hidden_states * per_layer_input
            hidden_states = self.post_per_layer_input_norm(self.per_layer_projection(hidden_states))
            hidden_states = residual + hidden_states

        return hidden_states * self.layer_scalar


class Gemma4TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.layer_types = layer_types(config)
        self.modes = kv_sharing_modes(config)
        self.first_kv_shared_layer_idx = config.num_hidden_layers - config.num_kv_shared_layers

        self.embed_tokens = Gemma4TextScaledWordEmbedding(
            config.vocab_size, config.hidden_size, self.padding_idx, embed_scale=config.hidden_size**0.5
        )
        self.layers = nn.ModuleList([Gemma4TextDecoderLayer(config, i, self.modes) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = text_rope(config)

        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if self.hidden_size_per_layer_input:
            ple_dim = config.num_hidden_layers * self.hidden_size_per_layer_input
            self.embed_tokens_per_layer = Gemma4TextScaledWordEmbedding(
                config.vocab_size_per_layer_input,
                ple_dim,
                self.padding_idx,
                embed_scale=self.hidden_size_per_layer_input**0.5,
            )
            self.per_layer_input_scale = 2.0**-0.5
            self.per_layer_model_projection = nn.Linear(config.hidden_size, ple_dim, bias=False)
            self.per_layer_model_projection_scale = config.hidden_size**-0.5
            self.per_layer_projection_norm = RMSNorm(self.hidden_size_per_layer_input, eps=config.rms_norm_eps)

    def get_per_layer_inputs(self, input_ids, inputs_embeds=None):
        if input_ids is None:
            with torch.no_grad():
                scale = self.config.hidden_size**0.5
                exact = (inputs_embeds[:, :, None, :] == self.embed_tokens.weight[None, None] * scale).all(dim=3)
                input_ids = exact.nonzero()[:, 2].view(inputs_embeds.shape[:2])
        return self.embed_tokens_per_layer(input_ids).reshape(
            *input_ids.shape, self.config.num_hidden_layers, self.hidden_size_per_layer_input
        )

    def project_per_layer_inputs(self, inputs_embeds, per_layer_inputs=None):
        projected = self.per_layer_model_projection(inputs_embeds) * self.per_layer_model_projection_scale
        projected = projected.reshape(
            *inputs_embeds.shape[:-1], self.config.num_hidden_layers, self.hidden_size_per_layer_input
        )
        projected = self.per_layer_projection_norm(projected)
        if per_layer_inputs is None:
            return projected
        return (projected + per_layer_inputs) * self.per_layer_input_scale

    def _mask_mapping(self, inputs_embeds, attention_mask, cache, position_ids):
        seq_len = inputs_embeds.shape[1]
        kv_len = seq_len if cache is None else cache.get_seq_length()
        cache_len = kv_len - seq_len
        padding = None
        if attention_mask is not None and not isinstance(attention_mask, dict):
            padding = attention_mask.bool()
        if isinstance(attention_mask, dict):
            return attention_mask
        return {
            "full_attention": make_causal_mask(
                seq_len, kv_len, cache_len, inputs_embeds.device, torch.float32, attn_mask=padding
            ),
            "sliding_attention": make_causal_mask(
                seq_len,
                kv_len,
                cache_len,
                inputs_embeds.device,
                torch.float32,
                attn_mask=padding,
                sliding_window=self.config.sliding_window,
            ),
        }

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        per_layer_inputs=None,
        shared_kv_states=None,
        lengths=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("exactly one of input_ids or inputs_embeds is required")
        if input_ids is not None and per_layer_inputs is not None:
            raise ValueError("per_layer_inputs cannot be passed with input_ids")
        if input_ids is not None:
            inputs_embeds = self.embed_tokens(input_ids)

        if self.hidden_size_per_layer_input:
            if per_layer_inputs is None:
                per_layer_inputs = self.get_per_layer_inputs(input_ids, inputs_embeds)
            per_layer_inputs = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)

        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)[None] + past

        masks = self._mask_mapping(inputs_embeds, attention_mask, cache, position_ids)
        cos_sin = {kind: rope(position_ids) for kind, rope in self.rotary_emb.items()}
        shared = {} if shared_kv_states is None else shared_kv_states

        for i, layer in enumerate(self.layers):
            ple = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            kind = self.layer_types[i]
            layer_cache = cache[i] if cache is not None else None
            inputs_embeds = layer(
                inputs_embeds,
                per_layer_input=ple,
                shared_kv_states=shared,
                position_embeddings=cos_sin[kind],
                attn_mask=masks[kind],
                cache=layer_cache,
                lengths=lengths,
            )
        return self.norm(inputs_embeds), shared


class Gemma4ForCausalLM(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Gemma4TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.final_logit_softcapping = config.get("final_logit_softcapping")

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None, labels=None):
        hidden, _ = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
        )
        logits = self.lm_head(hidden)
        if self.final_logit_softcapping is not None:
            logits = torch.tanh(logits / self.final_logit_softcapping) * self.final_logit_softcapping
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1))
        return logits, loss
