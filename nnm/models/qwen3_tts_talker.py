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
from nnm.cache import Cache, KVCache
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

    def forward(self, hidden, rotary_embeddings, cache=None):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), rotary_embeddings=rotary_embeddings, cache=cache)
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

    def forward(self, inputs_embeds, position_ids, cache=None):
        cos, sin = self.rotary(position_ids)
        hidden = inputs_embeds
        layers = cache.layers if cache is not None else [None] * len(self.layers)
        for layer, layer_cache in zip(self.layers, layers):
            hidden = layer(hidden, (cos, sin), layer_cache)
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

    def forward(self, hidden, rotary_embeddings, cache=None):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), rotary_embeddings=rotary_embeddings, cache=cache)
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

    def forward(self, inputs_embeds, position_ids, cache=None):
        cos, sin = self.rotary(position_ids)
        hidden = inputs_embeds
        layers = cache.layers if cache is not None else [None] * len(self.layers)
        for layer, layer_cache in zip(self.layers, layers):
            hidden = layer(hidden, (cos, sin), layer_cache)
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

    def generate_codes(self, input_ids, **kwargs):
        return Qwen3TTSTalkerGenerate(self).generate_codes(input_ids, **kwargs)


def suppressed_logits(logits, config):
    if config.vocab_size <= 1024:
        return logits
    logits = logits.clone()
    eos = logits[..., config.codec_eos_token_id].clone()
    logits[..., config.vocab_size - 1024 :] = float("-inf")
    logits[..., config.codec_eos_token_id] = eos
    return logits


def select_token(logits, do_sample, top_k, top_p, temperature):
    if not do_sample:
        return logits.argmax(dim=-1)
    logits = logits.float() / max(temperature, 1e-5)
    if top_k > 0:
        values, indices = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1)
        logits = torch.full_like(logits, float("-inf")).scatter(-1, indices, values)
    probabilities = logits.softmax(dim=-1)
    if top_p < 1.0:
        sorted_probabilities, sorted_indices = torch.sort(probabilities, descending=True, dim=-1)
        cumulative = sorted_probabilities.cumsum(dim=-1)
        mask = cumulative - sorted_probabilities > top_p
        sorted_probabilities = sorted_probabilities.masked_fill(mask, 0.0)
        probabilities = torch.zeros_like(probabilities).scatter(-1, sorted_indices, sorted_probabilities)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    return torch.multinomial(probabilities, num_samples=1).squeeze(-1)


class CodePredictorGenerate:
    """Incremental per-frame expansion shared by the cached predictor."""

    @staticmethod
    def run(predictor, past_hidden, token_embedding, cache=None, do_sample=False, top_k=50, top_p=1.0, temperature=0.9):
        model = predictor.model
        offset = cache.get_seq_length() if cache is not None else 0
        inputs = torch.cat([past_hidden, token_embedding], dim=1)
        positions = torch.arange(offset, offset + inputs.shape[1], device=inputs.device).view(1, -1)
        hidden = model(inputs, positions, cache=cache)
        codes = [select_token(predictor.lm_head[0](hidden[:, -1]), do_sample, top_k, top_p, temperature)]
        for step in range(1, predictor.config.num_code_groups - 1):
            position = torch.tensor([[offset + inputs.shape[1] + step - 1]], device=inputs.device)
            embed = model.codec_embedding[step - 1](codes[-1].unsqueeze(-1))
            hidden = model(embed, position, cache=cache)
            codes.append(select_token(predictor.lm_head[step](hidden[:, -1]), do_sample, top_k, top_p, temperature))
        return torch.stack(codes, dim=-1)


class Qwen3TTSTalkerGenerate:
    """Prompt assembly and autoregressive codec-token generation.

    The prompt layout mirrors the reference Qwen3TTSForConditionalGeneration:
    role embeds, codec think/bos prefill, optional speaker or voice-clone ICL
    block, then interleaved text and codec-pad embeds. Positions run all three
    M-RoPE streams identically (no vision input)."""

    def __init__(self, talker):
        self.talker = talker

    def embed_prompt(self, input_ids, speaker=None, language="auto", x_vector=None, non_streaming_mode=True):
        talker = self.talker
        config = talker.config
        device = input_ids.device
        dtype = input_ids.dtype

        tts_bos_embed, tts_eos_embed, tts_pad_embed = talker.embed_text(
            torch.tensor(
                [[config.tts_bos_token_id, config.tts_eos_token_id, config.tts_pad_token_id]], device=device, dtype=dtype
            )
        ).chunk(3, dim=1)

        speaker_embed = None
        if speaker is not None:
            speaker_embed = talker.model.codec_embedding(
                torch.tensor(config.spk_id[speaker.lower()], device=device, dtype=dtype)
            )

        language = (language or "auto").lower()
        language_id = None if language == "auto" else config.codec_language_id[language]

        if language_id is None:
            codec_prefill = [[config.codec_nothink_id, config.codec_think_bos_id, config.codec_think_eos_id]]
        else:
            codec_prefill = [[config.codec_think_id, config.codec_think_bos_id, language_id, config.codec_think_eos_id]]
        codec_prefill_embed = talker.model.codec_embedding(torch.tensor(codec_prefill, device=device, dtype=dtype))
        codec_bos_embed = talker.model.codec_embedding(
            torch.tensor([[config.codec_pad_id, config.codec_bos_id]], device=device, dtype=dtype)
        )

        role_embed = talker.embed_text(input_ids[:, :3])
        prompt_embed = (
            torch.cat((tts_pad_embed.expand(-1, codec_prefill_embed.shape[1] - 2, -1), tts_bos_embed), dim=1)
            + codec_prefill_embed[:, :-1]
        )
        talker_embed = torch.cat((role_embed, prompt_embed), dim=1)

        trailing_text = tts_pad_embed
        if x_vector is not None:
            talker_embed = torch.cat([talker_embed, tts_pad_embed + x_vector.view(1, 1, -1)], dim=1)
        else:
            if speaker_embed is not None:
                talker_embed = torch.cat([talker_embed, tts_pad_embed + speaker_embed.view(1, 1, -1)], dim=1)

        talker_embed = torch.cat([talker_embed, talker.embed_text(input_ids[:, 3:4]) + codec_bos_embed], dim=1)

        if x_vector is not None:
            raise NotImplementedError("ICL voice-clone prompt needs the reference branch")
        if non_streaming_mode:
            talker_embed = talker_embed[:, :-1]
            text_embed = torch.cat(
                (talker.embed_text(input_ids[:, 3:-5]), tts_eos_embed), dim=1
            ) + talker.model.codec_embedding(
                torch.tensor([[config.codec_pad_id] * (input_ids[:, 3:-5].shape[1] + 1)], device=device, dtype=dtype)
            )
            bos_embed = tts_pad_embed + talker.model.codec_embedding(
                torch.tensor([[config.codec_bos_id]], device=device, dtype=dtype)
            )
            talker_embed = torch.cat([talker_embed, text_embed, bos_embed], dim=1)

        return talker_embed, trailing_text, tts_pad_embed

    @torch.no_grad()
    def generate_codes(
        self,
        input_ids,
        speaker=None,
        language="auto",
        x_vector=None,
        max_new_tokens=4096,
        do_sample=True,
        top_k=50,
        top_p=1.0,
        temperature=0.9,
        subtalker_do_sample=False,
        subtalker_top_k=50,
        subtalker_top_p=1.0,
        subtalker_temperature=0.9,
        non_streaming_mode=True,
    ):
        talker = self.talker
        config = talker.config
        talker_embed, trailing_text, tts_pad_embed = self.embed_prompt(
            input_ids, speaker, language, x_vector, non_streaming_mode
        )

        capacity = talker_embed.shape[1] + max_new_tokens
        cache = Cache([KVCache(capacity) for _ in talker.model.layers])
        offset = 0
        positions = (
            torch.arange(offset, offset + talker_embed.shape[1], device=talker_embed.device).view(1, -1).expand(3, 1, -1)
        )
        hidden = talker.model(talker_embed, positions, cache=cache)
        offset += talker_embed.shape[1]
        token = select_token(suppressed_logits(talker.codec_head(hidden[:, -1]), config), do_sample, top_k, top_p, temperature)
        past_hidden = hidden[:, -1:]
        frames = []

        for _ in range(max_new_tokens):
            if token.item() == config.codec_eos_token_id:
                break
            token_embedding = talker.model.codec_embedding(token.unsqueeze(-1))
            predictor_cache = Cache(
                [KVCache(past_hidden.shape[1] + 1 + config.num_code_groups) for _ in talker.code_predictor.model.layers]
            )
            group_codes = CodePredictorGenerate.run(
                talker.code_predictor,
                past_hidden,
                token_embedding,
                cache=predictor_cache,
                do_sample=subtalker_do_sample,
                top_k=subtalker_top_k,
                top_p=subtalker_top_p,
                temperature=subtalker_temperature,
            )
            frame = torch.cat([token.unsqueeze(-1), group_codes], dim=-1)
            frames.append(frame)

            codec_embedding = token_embedding.clone()
            for index, code in enumerate(group_codes[0]):
                codec_embedding += talker.code_predictor.model.codec_embedding[index](code.view(1, 1))
            if len(frames) - 1 < trailing_text.shape[1]:
                codec_embedding = codec_embedding + trailing_text[:, len(frames) - 1]
            else:
                codec_embedding = codec_embedding + tts_pad_embed

            positions = torch.arange(offset, offset + 1, device=talker_embed.device).view(1, 1).expand(3, 1, 1)
            hidden = talker.model(codec_embedding, positions, cache=cache)
            offset += 1
            token = select_token(
                suppressed_logits(talker.codec_head(hidden[:, -1]), config), do_sample, top_k, top_p, temperature
            )
            past_hidden = hidden[:, -1:]

        if not frames:
            return torch.zeros(0, config.num_code_groups, dtype=torch.long)
        return torch.cat(frames, dim=0)
