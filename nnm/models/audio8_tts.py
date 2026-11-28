import torch
from functools import partial
from torch import nn

from nnm.cache import Cache, KVCache
from nnm.layers.attention import InterleavedRotarySelfAttention
from nnm.layers.mlp import GatedMLP
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import rotary_inv_freq
from nnm.layers.transformer import TransformerBlock
from nnm.models.falcon_h1 import FalconH1Model
from nnm.pretrained import PretrainedModel


def _top_k_top_p(scores, top_k, top_p):
    sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
    cumulative = torch.cumsum(torch.softmax(sorted_scores, dim=-1), dim=-1)
    positions = torch.arange(sorted_scores.shape[-1], device=scores.device)
    remove_sorted = (cumulative > top_p) | (positions >= top_k)
    remove_sorted[..., 0] = False
    remove = torch.zeros_like(remove_sorted).scatter(1, sorted_indices, remove_sorted)
    return scores.masked_fill(remove, float("-inf"))


def _gumbel_sample(scores, generator=None):
    probabilities = torch.softmax(scores, dim=-1)
    random = torch.rand(probabilities.shape, dtype=probabilities.dtype, device=probabilities.device, generator=generator)
    return torch.argmax(probabilities / -torch.log(random), dim=-1)


class Audio8TTS(PretrainedModel):
    """Dual autoregressive TTS: a Falcon-H1 slow branch emits one semantic token per
    frame, a small fast transformer fills the remaining codebooks of that frame."""

    module_name = "audio8_tts"

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.slow = FalconH1Model(config)
        self.codebook_embeddings = nn.Embedding(config.codebook_size * config.num_codebooks, config.hidden_size)
        self.fast_project_in = (
            nn.Identity() if config.fast_dim == config.hidden_size else nn.Linear(config.hidden_size, config.fast_dim)
        )
        self.fast_embeddings = nn.Embedding(config.codebook_size, config.fast_dim)
        self.fast_layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.fast_dim,
                    InterleavedRotarySelfAttention(
                        config.fast_dim,
                        config.fast_n_head,
                        config.fast_n_local_heads,
                        config.fast_head_dim,
                        qkv_bias=config.fast_attention_qkv_bias,
                        o_bias=config.fast_attention_o_bias,
                    ),
                    GatedMLP(config.fast_dim, config.fast_intermediate_size),
                    norm_layer=partial(RMSNorm, eps=config.norm_eps),
                )
                for _ in range(config.n_fast_layer)
            ]
        )
        self.fast_norm = RMSNorm(config.fast_dim, eps=config.norm_eps)
        self.fast_output = nn.Linear(config.fast_dim, config.codebook_size, bias=False)
        self.semantic_output = nn.Linear(config.hidden_size, config.codebook_size + 1, bias=False)
        self.register_buffer("fast_inv_freq", rotary_inv_freq(config.fast_head_dim, config.rope_base), persistent=False)
        self.semantic_begin_id = config.semantic_begin_id
        self.semantic_end_id = config.semantic_end_id
        self.eos_token_id = config.eos_token_id
        self.codebook_size = config.codebook_size
        self.num_codebooks = config.num_codebooks

    def _embed(self, input_ids):
        codebook_embeds = []
        for index in range(self.num_codebooks):
            codebook_embeds.append(self.codebook_embeddings(input_ids[:, index + 1] + index * self.codebook_size))
        codebook_sum = torch.stack(codebook_embeds, dim=1).sum(dim=1)
        semantic = (input_ids[:, 0] >= self.semantic_begin_id) & (input_ids[:, 0] <= self.semantic_end_id)
        codebook_sum = torch.where(semantic.unsqueeze(-1), codebook_sum, 0.0)
        return self.slow.embed_tokens(input_ids[:, 0]) + codebook_sum

    def forward(self, input_ids, attn_mask=None):
        hidden = self._embed(input_ids)
        normalized = self.slow(hidden, attn_mask=attn_mask)
        return self.semantic_output(normalized), normalized

    def create_cache(self, max_seq_length):
        return Cache.from_config(self.config, max_seq_length=max_seq_length)

    def _slow_step(self, input_ids, position_ids, attn_mask, cache):
        hidden = self.slow(self._embed(input_ids), attn_mask=attn_mask, position_ids=position_ids, cache=cache)
        hidden = hidden[:, -1:]
        return self.semantic_output(hidden)[:, -1], hidden

    def _fast_step(self, hidden, position, caches):
        angles = position * self.fast_inv_freq
        cos = angles.cos().to(torch.bfloat16).float().repeat_interleave(2, dim=-1)[None, None, None]
        sin = angles.sin().to(torch.bfloat16).float().repeat_interleave(2, dim=-1)[None, None, None]
        for layer, cache in zip(self.fast_layers, caches):
            hidden = layer(hidden, rotary_embeddings=(cos, sin), cache=cache)
        return self.fast_output(self.fast_norm(hidden))[:, -1]

    def _sample_semantic(self, logits, previous, top_k, top_p, temperature, do_sample, generator):
        scores = _top_k_top_p(logits, top_k, top_p) / max(temperature, 1e-5)
        if not do_sample:
            return scores.argmax(dim=-1)
        normal = _gumbel_sample(scores, generator=generator)
        high = _gumbel_sample(
            _top_k_top_p(logits, top_k, getattr(self.config, "ras_top_p", 0.9))
            / max(getattr(self.config, "ras_temperature", 1.0), 1e-5),
            generator=generator,
        )
        if previous is None:
            return normal
        repeated = (previous == normal[:, None]).any(dim=1)
        return torch.where(repeated & (normal < self.codebook_size), high, normal)

    def _generate_codebooks(self, slow_hidden, semantic, caches, top_k, top_p, temperature, do_sample, generator):
        for cache in caches:
            cache.clear()
        self._fast_step(self.fast_project_in(slow_hidden), 0, caches)
        current = semantic.clamp(0, self.codebook_size - 1)
        codebooks = [current]
        hidden = self.fast_embeddings(current)[:, None]
        for position in range(1, self.num_codebooks):
            scores = self._fast_step(hidden, position, caches)
            scores = _top_k_top_p(scores, top_k, top_p) / max(temperature, 1e-5)
            current = _gumbel_sample(scores, generator=generator) if do_sample else scores.argmax(dim=-1)
            codebooks.append(current)
            hidden = self.fast_embeddings(current)[:, None]
        return torch.stack(codebooks, dim=1)

    def _prepare_prompt(
        self,
        prefix_input_ids,
        prefix_attention_mask,
        suffix_input_ids,
        suffix_attention_mask,
        reference_codes=None,
        reference_code_lengths=None,
    ):
        device = self.slow.embed_tokens.weight.device
        prefix_input_ids = prefix_input_ids.to(device)
        suffix_input_ids = suffix_input_ids.to(device)
        prefix_attention_mask = prefix_attention_mask.to(device)
        suffix_attention_mask = suffix_attention_mask.to(device)
        rows = []
        for index in range(prefix_input_ids.shape[0]):
            prefix = prefix_input_ids[index, prefix_attention_mask[index].bool()]
            suffix = suffix_input_ids[index, suffix_attention_mask[index].bool()]
            if reference_codes is None:
                values = torch.zeros((self.num_codebooks + 1, prefix.numel() + suffix.numel()), dtype=torch.long, device=device)
                values[0] = torch.cat((prefix, suffix))
            else:
                codes = reference_codes[index, :, : int(reference_code_lengths[index])].long().to(device)
                values = torch.zeros(
                    (self.num_codebooks + 1, prefix.numel() + codes.shape[1] + suffix.numel()),
                    dtype=torch.long,
                    device=device,
                )
                values[0] = torch.cat((prefix, codes[0] + self.semantic_begin_id, suffix))
                values[1:, prefix.numel() : prefix.numel() + codes.shape[1]] = codes
            rows.append(values)
        width = max(row.shape[1] for row in rows)
        prompt = torch.full(
            (len(rows), self.num_codebooks + 1, width), self.config.pad_token_id, dtype=torch.long, device=device
        )
        prompt_mask = torch.zeros((len(rows), width), dtype=torch.long, device=device)
        for index, row in enumerate(rows):
            start = width - row.shape[1]
            prompt[index, :, start:] = row
            prompt_mask[index, start:] = 1
        return prompt, prompt_mask

    @torch.inference_mode()
    def generate(
        self,
        prefix_input_ids,
        prefix_attention_mask,
        suffix_input_ids,
        suffix_attention_mask,
        *,
        reference_codes=None,
        reference_code_lengths=None,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        do_sample=True,
        generator=None,
    ):
        prompt, prompt_mask = self._prepare_prompt(
            prefix_input_ids,
            prefix_attention_mask,
            suffix_input_ids,
            suffix_attention_mask,
            reference_codes,
            reference_code_lengths,
        )
        batch, _, width = prompt.shape
        if width >= self.config.max_seq_len:
            raise ValueError(f"prompt length {width} must be smaller than {self.config.max_seq_len}")
        max_new_tokens = min(max_new_tokens, self.config.max_seq_len - width)
        cache = self.create_cache(self.config.max_seq_len)
        fast_caches = [KVCache(self.num_codebooks) for _ in self.fast_layers]

        position_ids = prompt_mask.cumsum(-1).sub(1).clamp_min(0)
        logits, slow_hidden = self._slow_step(prompt, position_ids, prompt_mask, cache)
        prompt_lengths = prompt_mask.sum(-1)
        previous = None
        finished = torch.zeros(batch, dtype=torch.bool, device=prompt.device)
        code_lengths = torch.zeros(batch, dtype=torch.long, device=prompt.device)
        frames = []
        eos_index = self.codebook_size

        for step in range(max_new_tokens):
            active = ~finished
            semantic = self._sample_semantic(logits, previous, top_k, top_p, temperature, do_sample, generator)
            codebooks = self._generate_codebooks(
                slow_hidden, semantic, fast_caches, top_k, top_p, temperature, do_sample, generator
            )
            emitted = active & (semantic != eos_index)
            frames.append(torch.where(emitted[:, None], codebooks, -1))
            code_lengths += emitted.long()

            if previous is None:
                window = int(getattr(self.config, "ras_window_size", 10))
                previous = torch.zeros((batch, window), dtype=torch.long, device=prompt.device)
            else:
                previous = previous.roll(-1, dims=1)
                previous[:, -1] = semantic
            finished |= semantic.eq(eos_index)
            if finished.all():
                break

            semantic_full = torch.where(
                semantic == eos_index, torch.full_like(semantic, self.eos_token_id), semantic + self.semantic_begin_id
            )
            next_column = torch.cat((semantic_full[:, None], codebooks), dim=1).unsqueeze(-1)
            prompt_mask = torch.cat((prompt_mask, active.long()[:, None]), dim=1)
            position = (prompt_lengths + step)[:, None]
            logits, slow_hidden = self._slow_step(next_column, position, prompt_mask, cache)

        if not frames:
            return torch.empty((batch, self.num_codebooks, 0), dtype=torch.long, device=prompt.device), code_lengths
        codes = torch.stack(frames, dim=2)
        return codes[:, :, : int(code_lengths.max())], code_lengths
