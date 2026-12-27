import torch
from torch import nn

from nnm.layers.rope import RoPE, rotate_half


class Gemma4ClippableLinear(nn.Module):
    def __init__(self, config, in_features, out_features):
        super().__init__()
        self.use_clipped_linears = config.use_clipped_linears
        self.linear = nn.Linear(in_features, out_features, bias=False)
        if self.use_clipped_linears:
            self.register_buffer("input_min", torch.tensor(-float("inf")))
            self.register_buffer("input_max", torch.tensor(float("inf")))
            self.register_buffer("output_min", torch.tensor(-float("inf")))
            self.register_buffer("output_max", torch.tensor(float("inf")))

    def forward(self, hidden_states):
        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.input_min, self.input_max)
        hidden_states = self.linear(hidden_states)
        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.output_min, self.output_max)
        return hidden_states


def layer_types(config):
    types = config.get("layer_types")
    if types is None:
        pattern = config.get("sliding_window_pattern", 6)
        types = ["sliding_attention" if bool((i + 1) % pattern) else "full_attention" for i in range(config.num_hidden_layers)]
    types = list(types)
    if types[-1] != "full_attention":
        types[-1] = "full_attention"
    return types


def kv_sharing_modes(config):
    types = layer_types(config)
    num_layers = config.num_hidden_layers
    num_shared = config.num_kv_shared_layers
    if num_shared == num_layers:
        return ["reuse"] * num_layers
    first_shared = num_layers - num_shared
    modes = [None if i < first_shared else "reuse" for i in range(num_layers)]
    reversed_unshared = types[:first_shared][::-1]
    if sorted(set(reversed_unshared)) != sorted(set(types)):
        raise ValueError("KV-sharing producers must include every layer type used by consumers")
    for kind in set(types):
        modes[first_shared - 1 - reversed_unshared.index(kind)] = "store"
    return modes


def layer_geometry(config, index, kind):
    head_dim = config.get("global_head_dim", 512) if kind == "full_attention" else config.head_dim
    kv_heads = config.num_key_value_heads
    if kind == "full_attention" and config.get("attention_k_eq_v", False):
        global_kv_heads = config.get("num_global_key_value_heads")
        if global_kv_heads is not None:
            kv_heads = global_kv_heads
    overrides = config.get("per_layer_config")
    if overrides:
        layer_override = None
        for key in (index, str(index), f"{index:02d}"):
            if key in overrides:
                layer_override = overrides[key]
                break
        if layer_override:
            head_dim = layer_override.get("head_dim", head_dim)
            kv_heads = layer_override.get("num_key_value_heads", kv_heads)
    return head_dim, kv_heads


def proportional_inv_freq(head_dim, base, partial_rotary_factor=1.0, factor=1.0):
    rope_angles = int(partial_rotary_factor * head_dim // 2)
    inv_freq = 1.0 / (base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
    nope_angles = head_dim // 2 - rope_angles
    if nope_angles > 0:
        inv_freq = torch.cat((inv_freq, torch.zeros(nope_angles, dtype=torch.float32)))
    return inv_freq / factor


def text_rope(config):
    types = layer_types(config)
    ropes = {}
    for kind in sorted(set(types)):
        index = next(i for i, value in enumerate(types) if value == kind)
        head_dim, _ = layer_geometry(config, index, kind)
        params = config.rope_parameters[kind]
        if params["rope_type"] == "proportional":
            inv_freq = proportional_inv_freq(
                head_dim,
                params["rope_theta"],
                params.get("partial_rotary_factor", 1.0),
                params.get("factor", 1.0),
            )
        else:
            inv_freq = 1.0 / (params["rope_theta"] ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        ropes[kind] = RoPE(inv_freq)
    return ropes


def apply_native_rope(x, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim).to(x.dtype)
    sin = sin.unsqueeze(unsqueeze_dim).to(x.dtype)
    return x * cos + rotate_half(x) * sin
