from abc import ABC, abstractmethod

import torch


class CacheLayer(ABC):
    @abstractmethod
    def update(self, *args, **kwargs):
        pass

    @abstractmethod
    def clear(self):
        pass

    @abstractmethod
    def is_empty(self) -> bool:
        pass


class TokenCache(CacheLayer):
    """Length-dependent state: addressed by token position, croppable."""

    @abstractmethod
    def get_seq_length(self) -> int:
        pass


class KVCache(TokenCache):
    def __init__(self, max_seq_length: int):
        if max_seq_length < 1:
            raise ValueError("max_seq_length must be positive")
        self.max_seq_length = max_seq_length
        self.position = 0
        self._keys = None
        self._values = None

    def _allocate(self, key, value):
        shape = (*key.shape[:-2], self.max_seq_length, key.shape[-1])
        self._keys = torch.zeros(shape, dtype=key.dtype, device=key.device)
        shape = (*value.shape[:-2], self.max_seq_length, value.shape[-1])
        self._values = torch.zeros(shape, dtype=value.dtype, device=value.device)

    def update(self, key, value):
        length = key.shape[-2]
        end = self.position + length
        if end > self.max_seq_length:
            raise ValueError(f"kv cache overflow: {end} tokens > max_seq_length {self.max_seq_length}")
        if self._keys is None:
            self._allocate(key, value)
        self._keys[..., self.position : end, :] = key
        self._values[..., self.position : end, :] = value
        self.position = end
        return self._keys[..., :end, :], self._values[..., :end, :]

    def clear(self):
        self.position = 0

    def is_empty(self):
        return self.position == 0

    def get_seq_length(self) -> int:
        return self.position


class SlidingWindowKVCache(TokenCache):
    def __init__(self, window_size: int):
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self.cumulative_length = 0
        self._length = 0
        self._keys = None
        self._values = None

    def _allocate(self, key, value):
        shape = (*key.shape[:-2], self.window_size, key.shape[-1])
        self._keys = torch.zeros(shape, dtype=key.dtype, device=key.device)
        shape = (*value.shape[:-2], self.window_size, value.shape[-1])
        self._values = torch.zeros(shape, dtype=value.dtype, device=value.device)

    def update(self, key, value):
        length = key.shape[-2]
        if self._keys is None:
            self._allocate(key, value)

        if length == 1:
            if self._length + 1 > self.window_size:
                shift = self._length + 1 - self.window_size
                self._keys[..., : self._length - shift, :] = self._keys[..., shift : self._length, :].clone()
                self._values[..., : self._length - shift, :] = self._values[..., shift : self._length, :].clone()
                self._length -= shift
            self._keys[..., self._length : self._length + 1, :] = key
            self._values[..., self._length : self._length + 1, :] = value
            self._length += 1
            self.cumulative_length += 1
            return self._keys[..., : self._length, :], self._values[..., : self._length, :]

        if self._length:
            full_keys = torch.cat([self._keys[..., : self._length, :], key], dim=-2)
            full_values = torch.cat([self._values[..., : self._length, :], value], dim=-2)
        else:
            full_keys = key
            full_values = value

        store = min(self.cumulative_length + length, self.window_size - 1)
        self._keys[..., :store, :] = full_keys[..., -store:, :]
        self._values[..., :store, :] = full_values[..., -store:, :]
        self._length = store
        self.cumulative_length += length
        return full_keys, full_values

    def clear(self):
        self.cumulative_length = 0
        self._length = 0

    def is_empty(self):
        return self.cumulative_length == 0

    def get_seq_length(self) -> int:
        return self.cumulative_length

    @property
    def stored_length(self):
        return self._length


class StateCache(CacheLayer):
    """Length-independent state: named tensors replaced whole, never addressed by token."""


class ConvState(StateCache):
    def __init__(self, state_size: int):
        self.state_size = state_size
        self.state = None

    def update(self, x):
        if self.state is None:
            if x.shape[-1] >= self.state_size:
                self.state = x[..., -self.state_size :]
            else:
                self.state = torch.nn.functional.pad(x, (self.state_size - x.shape[-1], 0))
        else:
            self.state = torch.cat([self.state, x], dim=-1)
            self.state = self.state[..., -self.state_size :]
        return self.state

    def clear(self):
        self.state = None

    def is_empty(self):
        return self.state is None


class MambaState(StateCache):
    def __init__(self, conv_state=None, ssm_state=None):
        self.conv_state = conv_state
        self.ssm_state = ssm_state

    def update(self, conv_state, ssm_state):
        self.conv_state = conv_state
        self.ssm_state = ssm_state

    def clear(self):
        self.conv_state = None
        self.ssm_state = None

    def is_empty(self):
        return self.conv_state is None and self.ssm_state is None


class Mamba3State(StateCache):
    """Mamba-3 keeps four tensors: a cumulative rotation angle, the complex SSM state,
    and the previous ``k``/``v`` needed by the trapezoidal write."""

    def __init__(self, angle_state=None, ssm_state=None, k_state=None, v_state=None):
        self.angle_state = angle_state
        self.ssm_state = ssm_state
        self.k_state = k_state
        self.v_state = v_state

    def reset(self, batch, nheads, rank, headdim, d_state, num_angles, device):
        self.angle_state = torch.zeros(batch, nheads, num_angles, device=device)
        self.ssm_state = torch.zeros(batch, nheads, headdim, d_state, device=device)
        self.k_state = torch.zeros(batch, nheads, rank, d_state, device=device)
        self.v_state = torch.zeros(batch, nheads, headdim, device=device)

    def update(self, angle_state, ssm_state, k_state, v_state):
        self.angle_state = angle_state
        self.ssm_state = ssm_state
        self.k_state = k_state
        self.v_state = v_state

    def clear(self):
        self.angle_state = None
        self.ssm_state = None
        self.k_state = None
        self.v_state = None

    def is_empty(self):
        return all(value is None for value in (self.angle_state, self.ssm_state, self.k_state, self.v_state))


class RwkvState(StateCache):
    def __init__(self, x_prev_att=None, x_prev_ffn=None, wkv_state=None):
        self.x_prev_att = x_prev_att
        self.x_prev_ffn = x_prev_ffn
        self.wkv_state = wkv_state

    def update(self, x_prev_att, x_prev_ffn, wkv_state):
        self.x_prev_att = x_prev_att
        self.x_prev_ffn = x_prev_ffn
        self.wkv_state = wkv_state

    def clear(self):
        self.x_prev_att = None
        self.x_prev_ffn = None
        self.wkv_state = None

    def is_empty(self):
        return self.x_prev_att is None and self.x_prev_ffn is None and self.wkv_state is None


class DeltaState(StateCache):
    def __init__(self, conv_state=None, recurrent_state=None):
        self.conv_state = conv_state
        self.recurrent_state = recurrent_state

    def update(self, conv_state, recurrent_state):
        self.conv_state = conv_state
        self.recurrent_state = recurrent_state

    def clear(self):
        self.conv_state = None
        self.recurrent_state = None

    def is_empty(self):
        return self.conv_state is None and self.recurrent_state is None


def _kv_cache(config, max_seq_length):
    return KVCache(max_seq_length)


def _sliding_cache(config, max_seq_length):
    return SlidingWindowKVCache(config.sliding_window)


def _conv_cache(config, max_seq_length):
    return ConvState(config.conv_L_cache)


def _mamba_cache(config, max_seq_length):
    return MambaState()


def _mamba3_cache(config, max_seq_length):
    return Mamba3State()


def _rwkv_cache(config, max_seq_length):
    return RwkvState()


def _delta_cache(config, max_seq_length):
    return DeltaState()


LAYER_CACHES = {
    "full_attention": _kv_cache,
    "sliding_attention": _sliding_cache,
    "conv": _conv_cache,
    "linear_attention": _delta_cache,
    "mamba": _mamba_cache,
    "mamba3": _mamba3_cache,
    "rwkv": _rwkv_cache,
}


class Cache:
    def __init__(self, layers: list[CacheLayer], shared=None):
        self.layers = list(layers)
        self.shared = {} if shared is None else shared

    @classmethod
    def from_config(cls, config, *, max_seq_length: int, kinds=None):
        kinds = LAYER_CACHES if kinds is None else kinds
        layer_types = getattr(config, "layer_types", None)
        if layer_types is None:
            layer_types = ["full_attention"] * config.num_hidden_layers
        layers = []
        for layer_type in layer_types:
            if layer_type not in kinds:
                raise ValueError(f"unknown cache layer type: {layer_type!r}")
            layers.append(kinds[layer_type](config, max_seq_length))
        return cls(layers)

    def __len__(self):
        return len(self.layers)

    def __iter__(self):
        return iter(self.layers)

    def __getitem__(self, index):
        return self.layers[index]

    def get_seq_length(self) -> int:
        for layer in self.layers:
            if isinstance(layer, TokenCache):
                return layer.get_seq_length()
        return 0

    def clear(self):
        for layer in self.layers:
            layer.clear()
        self.shared.clear()

    def is_empty(self) -> bool:
        return all(layer.is_empty() for layer in self.layers)
