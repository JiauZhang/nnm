import math

import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.delta_rule import delta_chunked, delta_recurrent, l2norm
from nnm.layers.mlp import GatedMLP
from nnm.layers.moe import dispatch_experts
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import apply_rope, rotary_inv_freq
from nnm.pretrained import PretrainedModel


class Qwen4RMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, activation="silu"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = activation

    def forward(self, hidden, gate):
        dtype = hidden.dtype
        hidden = hidden.float()
        hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        hidden = self.weight * hidden.to(dtype)
        if self.activation == "silu":
            hidden = hidden * F.silu(gate.float())
        else:
            hidden = hidden * torch.sigmoid(gate.float())
        return hidden.to(dtype)


SPLITMIX_GAMMA = 11400714819323198485
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
MASK64 = (1 << 63) - 1
PRIME_1 = 10007


def splitmix64(value):
    value = (value + SPLITMIX_GAMMA) & ((1 << 64) - 1)
    value = ((value ^ (value >> 30)) * SPLITMIX_M1) & ((1 << 64) - 1)
    value = ((value ^ (value >> 27)) * SPLITMIX_M2) & ((1 << 64) - 1)
    return (value ^ (value >> 31)) & ((1 << 64) - 1)


def is_prime(value):
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def nth_prime_after(start, count):
    prime = start
    for _ in range(count):
        prime += 1
        while not is_prime(prime):
            prime += 1
    return prime


def build_layer_multipliers(vocab_size, ngram_size, layer_index, seed):
    multiplier_max = MASK64 // max(vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + PRIME_1 * layer_index
    return [
        2 * (splitmix64((base_seed + SPLITMIX_GAMMA * (index + 1)) & MASK64) % half_bound) + 1 for index in range(ngram_size)
    ]


class Qwen4NgramShard(nn.Module):
    def __init__(self, rows, head_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(rows, head_dim))


class Qwen4NgramTable(nn.Module):
    def __init__(self, rows, head_dim, parts):
        super().__init__()
        self.shards = nn.ModuleList(Qwen4NgramShard(rows, head_dim) for _ in range(parts))
        self.weight_scale = nn.Parameter(torch.ones(1))


class Qwen4NgramEmbedding(nn.Module):
    def __init__(self, config, embedding_dim, layer_index):
        super().__init__()
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.num_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.head_dim = embedding_dim // self.num_heads
        self.eos_token_id = config.eos_token_id
        sizes, offsets, total = [], [], 0
        for head in range(self.num_heads):
            size = nth_prime_after(config.ngram_vocab_size_base - 1, layer_index * self.num_heads + head + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        divisor = config.make_ngram_vocab_size_divisible_by
        padded = math.ceil(total / divisor) * divisor
        parts = config.split_ngram_parts
        rows = math.ceil(padded / parts)
        self.shard_rows = rows
        self.ngram_embedding = Qwen4NgramTable(rows, self.head_dim, parts)
        self.register_buffer(
            "layer_multipliers",
            torch.tensor(build_layer_multipliers(config.vocab_size, self.ngram_size, layer_index, config.get("seed", 0) or 0)),
        )
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.tensor(offsets, dtype=torch.long))

    def _shift(self, tokens, shift):
        if shift == 0:
            return tokens
        batch, length = tokens.shape
        positions = torch.arange(length, device=tokens.device)
        eos_positions = torch.where(tokens == self.eos_token_id, positions, -1)
        previous = torch.cat([eos_positions.new_full((batch, 1), -1), torch.cummax(eos_positions, dim=1).values[:, :-1]], dim=1)
        segment_start = previous + 1
        in_segment = positions.unsqueeze(0) - segment_start
        source = positions - shift
        gathered = tokens.gather(1, source.clamp_min(0).unsqueeze(0).expand(batch, -1))
        valid = (in_segment >= shift) & (source.unsqueeze(0) >= 0)
        return torch.where(valid, gathered, tokens.new_full((), self.eos_token_id))

    def _lookup(self, rows):
        flat = rows.reshape(-1)
        part = torch.div(flat, self.shard_rows, rounding_mode="floor")
        local = flat - part * self.shard_rows
        weight = self.ngram_embedding.shards[0].weight
        output = torch.empty(flat.shape[0], self.head_dim, dtype=weight.dtype, device=weight.device)
        for index, shard in enumerate(self.ngram_embedding.shards):
            selected = part == index
            if selected.any():
                output[selected] = shard.weight[local[selected]]
        return output.view(*rows.shape, self.head_dim)

    def forward(self, input_ids):
        input_ids = input_ids.long()
        history = torch.cat([input_ids.new_full((input_ids.shape[0], self.context_len), self.eos_token_id), input_ids], dim=-1)
        shifted = [self._shift(history, shift) for shift in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[position] * self.layer_multipliers[position])
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes.view(1, 1, -1)) + offsets.view(1, 1, -1))
        rows = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]
        return self._lookup(rows).flatten(-2)


class Qwen4PLE(nn.Module):
    def __init__(self, config, layer_index):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.ple_embedding = Qwen4NgramEmbedding(config, config.ple_embed_dim, layer_index)
        conv_dim = self.hidden_size * self.hc_count
        self.key_proj = nn.Linear(config.ple_embed_dim, conv_dim, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = RMSNorm(conv_dim, group_size=self.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.norm_query = RMSNorm(conv_dim, group_size=self.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.norm_conv = RMSNorm(conv_dim, group_size=self.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.conv1d = nn.Conv1d(
            conv_dim,
            conv_dim,
            kernel_size=config.ple_conv_kernel_size,
            groups=conv_dim,
            dilation=config.ngram_size,
            bias=False,
        )

    def forward(self, hidden, input_ids):
        embeddings = self.ple_embedding(input_ids)
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(embeddings)
        query = self.norm_query(hidden).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        normed = self.norm_conv(gated.flatten(-2))
        window = (self.conv1d.kernel_size[0] - 1) * self.conv1d.dilation[0]
        convolved = F.conv1d(
            normed.transpose(1, 2),
            self.conv1d.weight,
            None,
            groups=self.conv1d.groups,
            dilation=self.conv1d.dilation[0],
            padding=window,
        )
        convolved = F.silu(convolved)[..., : normed.shape[1]].transpose(1, 2)
        return gated.flatten(-2) + convolved


class Qwen4Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.weight = nn.Parameter(torch.zeros(config.num_experts, config.hidden_size))

    def forward(self, hidden):
        logits = F.linear(hidden, self.weight)
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        top_value, top_index = probs.topk(self.top_k, dim=-1)
        top_value = top_value / top_value.sum(dim=-1, keepdim=True)
        return logits, top_value.to(logits.dtype), top_index


class Qwen4SparseMoe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = Qwen4Router(config)
        self.experts = nn.ModuleList(
            GatedMLP(config.hidden_size, config.moe_intermediate_size) for _ in range(config.num_experts)
        )
        self.shared_expert = GatedMLP(config.hidden_size, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden):
        batch, length, dim = hidden.shape
        flat = hidden.reshape(-1, dim)
        _, weights, indices = self.gate(flat)
        output = dispatch_experts(self.experts, flat, indices, weights)
        shared = self.shared_expert(flat)
        return (output + torch.sigmoid(self.shared_expert_gate(flat)) * shared).view(batch, length, dim)


class Qwen4GatedResidual(nn.Module):
    def __init__(self, config, use_combine=True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_norm = RMSNorm(hc_hidden, group_size=self.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.input_mix_weight_down = nn.Linear(hc_hidden, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden, bias=False)
        self.block_inject_weight = nn.Linear(hc_hidden, self.hc_count, bias=False) if use_combine else None

    def forward(self, hidden):
        normed = self.hc_norm(hidden)
        weight = torch.sigmoid(self.input_mix_weight_up(F.silu(self.input_mix_weight_down(normed) / self.hc_count)))
        weight = weight.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = (weight * normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        injection = 2 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, hidden, injection


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.chunk_size = getattr(config, "delta_chunk_size", 64)
        conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, self.conv_kernel_size, groups=conv_dim, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = Qwen4RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(config.hidden_size, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)

    def forward(self, hidden, conv_state=None, recurrent_state=None):
        batch, length, _ = hidden.shape
        z = self.in_proj_z(hidden).view(batch, length, self.num_v_heads, self.head_v_dim)
        beta = torch.sigmoid(self.in_proj_b(hidden))
        decay = torch.exp(-self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden).float() + self.dt_bias))
        mixed, conv_state = self._conv(hidden, conv_state)
        query, key, value = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = l2norm(query.view(batch, length, self.num_k_heads, self.head_k_dim))
        key = l2norm(key.view(batch, length, self.num_k_heads, self.head_k_dim))
        value = value.view(batch, length, self.num_v_heads, self.head_v_dim)
        group = self.num_v_heads // self.num_k_heads
        query = query.repeat_interleave(group, dim=2)
        key = key.repeat_interleave(group, dim=2)
        if length > 1:
            output, state = delta_chunked(
                query, key, value, beta, decay, None, chunk_size=self.chunk_size, state=recurrent_state
            )
        else:
            output, state = delta_recurrent(query, key, value, beta, decay, None, state=recurrent_state)
        output = self.norm(output.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(output.view(batch, length, -1).to(hidden.dtype)), conv_state, state

    def _conv(self, hidden, conv_state):
        window = self.conv_kernel_size - 1
        channels = self.key_dim * 2 + self.value_dim
        projected = self.in_proj_qkv(hidden).transpose(1, 2)
        if conv_state is not None:
            windowed = torch.cat([conv_state, projected], dim=-1)
            convolved = F.conv1d(windowed, self.conv1d.weight, None, groups=channels)
            state = windowed[..., -window:]
        else:
            convolved = F.conv1d(projected, self.conv1d.weight, None, groups=channels, padding=window)
            convolved = convolved[..., : projected.shape[-1]]
            state = projected[..., -window:]
            if state.shape[-1] < window:
                state = F.pad(state, (window - state.shape[-1], 0))
        return F.silu(convolved).transpose(1, 2), state


class Qwen4QSAIndexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.indexer_n_heads
        self.num_kv_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.index_qk_proj = nn.Linear(config.hidden_size, (self.num_heads + self.num_kv_heads) * self.head_dim, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, zero_centered=True)
        self.k_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, zero_centered=True)

    def forward(self, hidden, cos, sin):
        batch, length, _ = hidden.shape
        projected = self.index_qk_proj(hidden)
        query, key = projected.split([self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim], dim=-1)
        query = self.q_layernorm(query.view(batch, length, self.num_heads, self.head_dim))
        query = apply_rotary(query, cos, sin)
        key = key.view(batch, length, self.num_kv_heads, self.head_dim)
        ratio = self.compress_ratio
        groups = (length + ratio - 1) // ratio
        padded = F.pad(key, (0, 0, 0, 0, 0, groups * ratio - length))
        blocks = padded.view(batch, groups, ratio, self.num_kv_heads, self.head_dim).mean(dim=2)
        block_cos = cos[:, ::ratio][:, :groups] if cos.dim() == 3 else cos[::ratio][:groups]
        block_sin = sin[:, ::ratio][:, :groups] if sin.dim() == 3 else sin[::ratio][:groups]
        blocks = self.k_layernorm(blocks)
        blocks = apply_rotary(blocks, block_cos, block_sin)
        group = self.num_heads // self.num_kv_heads
        blocks = blocks.repeat_interleave(group, dim=2)
        scores = torch.einsum("blhd,bghd->blhg", query.float(), blocks.float())
        scores = scores.relu().sum(dim=-2) / math.sqrt(self.head_dim)
        return select_block_indices(scores, self.compress_ratio, self.budget, length)


def select_block_indices(scores, group_size, budget, length):
    batch = scores.shape[0]
    groups = scores.shape[-1]
    block_budget = budget // group_size
    positions = torch.arange(length, device=scores.device)
    complete = ((positions + 1) // group_size).clamp(max=groups)
    candidates = torch.arange(groups, device=scores.device)
    visible = candidates[None, :] < complete[:, None]
    masked = scores.masked_fill(~visible.unsqueeze(0), float("-inf"))
    count = min(block_budget, groups)
    _, selected = masked.topk(count, dim=-1)
    tail = complete[:, None] * group_size + torch.arange(group_size - 1, device=scores.device)[None, :]
    tail = tail.masked_fill(tail >= (positions + 1)[:, None], -1).unsqueeze(0).expand(batch, -1, -1)
    tokens = (selected * group_size).unsqueeze(-1) + torch.arange(group_size, device=scores.device)
    indices = torch.cat([tokens.flatten(2, 3), tail], dim=-1)
    return indices.masked_fill(indices >= (positions + 1)[None, :, None], -1)


def apply_rotary(hidden, cos, sin):
    dim = cos.shape[-1]
    if cos.dim() == 2:
        cos, sin = cos[None], sin[None]
    if hidden.dim() == 4:
        cos, sin = cos[:, :, None], sin[:, :, None]
    else:
        cos, sin = cos[:, None], sin[:, None]
    rotated, rest = hidden[..., :dim], hidden[..., dim:]
    return torch.cat([apply_rope(rotated, cos, sin), rest], dim=-1)


class Qwen4SparseAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, zero_centered=True)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, zero_centered=True)
        self.indexer = Qwen4QSAIndexer(config)

    def forward(self, hidden, cos, sin):
        batch, length, _ = hidden.shape
        query, gate = self.q_proj(hidden).view(batch, length, self.num_heads, self.head_dim * 2).chunk(2, dim=-1)
        query = self.q_norm(query)
        key = self.k_norm(self.k_proj(hidden).view(batch, length, self.num_kv_heads, self.head_dim))
        value = self.v_proj(hidden).view(batch, length, self.num_kv_heads, self.head_dim)
        query = apply_rotary(query, cos, sin)
        key = apply_rotary(key, cos, sin)
        indices = self.indexer(hidden, cos, sin)
        output = sparse_attention(query, key, value, indices, self.scale)
        return self.o_proj((output * torch.sigmoid(gate)).view(batch, length, -1))


def sparse_attention(query, key, value, indices, scale):
    batch, length, heads, dim = query.shape
    group = heads // key.shape[2]
    key = key.repeat_interleave(group, dim=2)
    value = value.repeat_interleave(group, dim=2)
    valid = indices >= 0
    batch_index = torch.arange(batch, device=query.device)[:, None, None]
    gathered = indices.clamp_min(0)
    key = key[batch_index, gathered]
    value = value[batch_index, gathered]
    logits = torch.einsum("bqhd,bqkhd->bqhk", query, key) * scale
    logits = logits.masked_fill(~valid.unsqueeze(2), float("-inf"))
    return torch.einsum("bqhk,bqkhd->bqhd", logits.softmax(dim=-1), value)


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx, layer_type):
        super().__init__()
        self.layer_type = layer_type
        if layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config)
            self.self_attn = None
        else:
            self.self_attn = Qwen4SparseAttention(config)
            self.linear_attn = None
        self.mlp = Qwen4SparseMoe(config)
        ple_index = config.ple_layer_ids.index(layer_idx + 1) if layer_idx + 1 in config.ple_layer_ids else None
        self.ple = Qwen4PLE(config, ple_index) if ple_index is not None else None
        self.attn_hyper_connection = Qwen4GatedResidual(config)
        self.mlp_hyper_connection = Qwen4GatedResidual(config)

    def forward(self, hidden, cos=None, sin=None, input_ids=None):
        if self.ple is not None:
            hidden = hidden + self.ple(hidden, input_ids)
        stream, hyper, weights = self.attn_hyper_connection(hidden)
        if self.self_attn is None:
            stream = self.linear_attn(stream)[0]
        else:
            stream = self.self_attn(stream, cos, sin)
        hidden = hyper + (stream.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
        stream, hyper, weights = self.mlp_hyper_connection(hidden)
        stream = self.mlp(stream)
        return hyper + (stream.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


class Qwen4Rotary(nn.Module):
    def __init__(self, config):
        super().__init__()
        rope = config.rope_parameters
        self.rope_dim = int(config.head_dim * rope["partial_rotary_factor"]) // 2
        self.theta = rope["rope_theta"]

    def forward(self, position_ids, dtype=None):
        if position_ids.dim() == 2:
            position_ids = position_ids[None].expand(3, -1, -1)
        device = position_ids.device
        inv_freq = rotary_inv_freq(self.rope_dim * 2, self.theta, rotary_dim=self.rope_dim * 2).to(device)
        freqs = position_ids.float()[..., None] * inv_freq
        axes = (torch.arange(self.rope_dim, device=device) % 3).view(1, 1, 1, -1)
        axes = axes.expand(1, freqs.shape[1], freqs.shape[2], -1)
        merged = freqs.gather(0, axes).squeeze(0)
        angles = torch.cat([merged, merged], dim=-1)
        cos, sin = angles.cos(), angles.sin()
        if dtype is not None:
            cos, sin = cos.to(dtype), sin.to(dtype)
        return cos, sin


class Qwen4TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, getattr(config, "pad_token_id", None))
        self.layers = nn.ModuleList(
            [Qwen4DecoderLayer(config, layer_idx, layer_type) for layer_idx, layer_type in enumerate(config.layer_types)]
        )
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)
        self.rotary = Qwen4Rotary(config)

    def forward(self, input_ids=None, inputs_embeds=None, position_ids=None, ple_input_ids=None, return_streams=False):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if ple_input_ids is None:
            ple_input_ids = input_ids
        if position_ids is None:
            length = inputs_embeds.shape[1]
            position_ids = torch.arange(length, device=inputs_embeds.device)[None].expand(inputs_embeds.shape[0], -1)
        cos, sin = self.rotary(position_ids, inputs_embeds.dtype)
        hidden = inputs_embeds.repeat(1, 1, self.hc_count)
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, ple_input_ids)
        mixed = self.hyper_connection_mixer(hidden)
        return (mixed, hidden) if return_streams else mixed


class Qwen4MTP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hc_count = config.hc_count
        self.pre_fc_norm_hidden = RMSNorm(config.hidden_size * config.hc_count, eps=config.rms_norm_eps, zero_centered=True)
        self.pre_fc_norm_embedding = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
        self.fc_hidden = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.fc_embedding = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.layers = nn.ModuleList(
            [Qwen4DecoderLayer(config, index, "indexed_attention") for index in range(config.mtp_num_hidden_layers)]
        )
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)

    def forward(self, hidden, next_embeds, cos, sin):
        mixed = self.pre_fc_norm_hidden(hidden).unflatten(-1, (self.hc_count, -1)).mean(-2)
        stream = self.fc_hidden(mixed) + self.fc_embedding(self.pre_fc_norm_embedding(next_embeds))
        stream = stream.repeat(1, 1, self.hc_count)
        for layer in self.layers:
            stream = layer(stream, cos, sin, None)
        return self.hyper_connection_mixer(stream)


class Qwen4LM(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Qwen4TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, position_ids=None):
        hidden = self.model(input_ids, position_ids=position_ids)
        return self.lm_head(hidden)
