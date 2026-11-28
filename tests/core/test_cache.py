import pytest
import torch

from nnm.cache import (
    LAYER_CACHES,
    Cache,
    ConvState,
    DeltaState,
    KVCache,
    Mamba3State,
    MambaState,
    RwkvState,
    SlidingWindowKVCache,
    TokenCache,
)


def test_kv_cache_writes_in_place():
    cache = KVCache(max_seq_length=8)
    assert cache.is_empty()
    assert cache.get_seq_length() == 0

    k1 = torch.randn(2, 4, 3, 16)
    v1 = torch.randn(2, 4, 3, 16)
    k_out, v_out = cache.update(k1, v1)

    assert not cache.is_empty()
    assert cache.get_seq_length() == 3
    assert torch.equal(k_out, k1)
    assert torch.equal(v_out, v1)

    k2 = torch.randn(2, 4, 5, 16)
    v2 = torch.randn(2, 4, 5, 16)
    k_out, v_out = cache.update(k2, v2)

    assert cache.get_seq_length() == 8
    assert torch.equal(k_out, torch.cat([k1, k2], dim=-2))
    assert torch.equal(v_out, torch.cat([v1, v2], dim=-2))

    cache.clear()
    assert cache.is_empty()
    assert cache.get_seq_length() == 0


def test_kv_cache_rejects_overflow():
    cache = KVCache(max_seq_length=4)
    tensor = torch.randn(2, 4, 3, 16)
    cache.update(tensor, tensor)

    with pytest.raises(ValueError, match="overflow"):
        cache.update(tensor, tensor)


def test_sliding_window_cache_returns_the_window_context():
    cache = SlidingWindowKVCache(window_size=4)
    chunks = [torch.randn(2, 4, size, 16) for size in (3, 2, 5)]

    returned = [cache.update(chunk, chunk)[0] for chunk in chunks]

    for index, chunk in enumerate(chunks):
        context = torch.cat(chunks[:index], dim=-2) if index else None
        expected = chunk if context is None else torch.cat([context[:, :, -3:, :], chunk], dim=-2)
        assert torch.equal(returned[index], expected)


def test_sliding_window_cache_keeps_the_window():
    cache = SlidingWindowKVCache(window_size=10)

    k1 = torch.randn(2, 4, 10, 16)
    cache.update(k1, k1)
    assert cache.get_seq_length() == 10
    assert cache.stored_length == 9

    k2 = torch.randn(2, 4, 15, 16)
    cache.update(k2, k2)
    assert cache.get_seq_length() == 25
    assert cache.stored_length == 9
    assert torch.equal(cache._keys[..., :9, :], torch.cat([k1, k2], dim=-2)[:, :, -9:, :])


def test_sliding_window_decode_is_bounded():
    cache = SlidingWindowKVCache(window_size=4)

    for index in range(10):
        token = torch.full((1, 2, 1, 8), index)
        keys, _ = cache.update(token, token)
        assert keys.shape[-2] <= 4

    assert cache.get_seq_length() == 10


def test_conv_state_keeps_the_recent_window():
    cache = ConvState(state_size=4)
    assert cache.is_empty()

    state = cache.update(torch.randn(2, 8, 3))
    assert torch.equal(state, cache.state)
    assert state.shape == (2, 8, 4)

    cache.clear()
    assert cache.is_empty()


def test_state_cache_holds_named_fields():
    cache = MambaState()
    assert cache.is_empty()
    assert cache.conv_state is None
    assert cache.ssm_state is None

    conv_state = torch.randn(2, 8, 3)
    ssm_state = torch.randn(2, 4, 8, 16)
    cache.update(conv_state, ssm_state)
    assert torch.equal(cache.conv_state, conv_state)
    assert torch.equal(cache.ssm_state, ssm_state)
    assert not cache.is_empty()

    cache.clear()
    assert cache.is_empty()


def test_rwkv_and_delta_state_fields():
    rwkv = RwkvState()
    assert rwkv.is_empty()
    rwkv.update(torch.randn(2, 8), torch.randn(2, 8), torch.randn(2, 4, 8, 8))
    assert not rwkv.is_empty()

    delta = DeltaState()
    assert delta.is_empty()
    delta.update(torch.randn(2, 16, 3), torch.randn(2, 4, 8, 8))
    assert not delta.is_empty()
    assert rwkv.x_prev_att is not None and delta.conv_state is not None


def test_token_and_state_cache_kinds():
    assert isinstance(KVCache(4), TokenCache)
    assert isinstance(SlidingWindowKVCache(4), TokenCache)
    assert not isinstance(ConvState(3), TokenCache)
    assert not isinstance(MambaState(), TokenCache)


def test_cache_length_comes_from_token_layers():
    cache = Cache([MambaState(), KVCache(max_seq_length=8), SlidingWindowKVCache(window_size=4)])
    assert len(cache) == 3
    assert cache.get_seq_length() == 0

    k = torch.randn(2, 4, 3, 16)
    cache[0].update(k, None)
    assert cache.get_seq_length() == 0

    cache[1].update(k, k)
    assert cache.get_seq_length() == 3


def test_cache_without_token_layers_has_no_length():
    cache = Cache([MambaState(), RwkvState(), DeltaState()])
    assert cache.get_seq_length() == 0
    assert cache.is_empty()

    cache[0].update(torch.randn(2, 8, 3), None)
    assert not cache.is_empty()
    assert cache.get_seq_length() == 0


def test_cache_clear_resets_layers_and_shared():
    cache = Cache([MambaState(), KVCache(max_seq_length=8)])
    cache[0].update(torch.randn(2, 8, 3), None)
    k = torch.randn(2, 4, 3, 16)
    cache[1].update(k, k)
    cache.shared["v_first"] = torch.randn(2, 1, 8)

    cache.clear()
    assert cache.is_empty()
    assert cache.shared == {}
    assert cache.get_seq_length() == 0


def test_from_config_defaults_to_full_attention():
    class Config:
        num_hidden_layers = 3

    cache = Cache.from_config(Config(), max_seq_length=16)
    assert len(cache) == 3
    assert all(isinstance(layer, KVCache) for layer in cache)
    assert cache[0].max_seq_length == 16


def test_from_config_reads_layer_types():
    class Config:
        num_hidden_layers = 4
        layer_types = ["conv", "sliding_attention", "full_attention", "conv"]
        sliding_window = 8
        conv_L_cache = 3

    cache = Cache.from_config(Config(), max_seq_length=16)
    assert isinstance(cache[0], ConvState)
    assert isinstance(cache[1], SlidingWindowKVCache)
    assert isinstance(cache[2], KVCache)
    assert isinstance(cache[3], ConvState)
    assert cache.get_seq_length() == 0


def test_from_config_rejects_unknown_layer_type():
    class Config:
        layer_types = ["full_attention", "mystery"]

    with pytest.raises(ValueError, match="unknown cache layer type"):
        Cache.from_config(Config(), max_seq_length=16)


def test_from_config_accepts_custom_kinds():
    class Config:
        num_hidden_layers = 2
        layer_types = ["full_attention", "mamba"]

    class FakePagedCache(KVCache):
        pass

    kinds = {**LAYER_CACHES, "full_attention": lambda config, n: FakePagedCache(n)}
    cache = Cache.from_config(Config(), max_seq_length=16, kinds=kinds)
    assert isinstance(cache[0], FakePagedCache)
    assert isinstance(cache[1], MambaState)


def test_mamba3_state_allocates_and_clears():
    class Config:
        num_hidden_layers = 1
        layer_types = ["mamba3"]

    cache = Cache.from_config(Config(), max_seq_length=8)
    assert isinstance(cache[0], Mamba3State)
    cache[0].reset(2, 4, 1, 8, 8, 2, torch.device("cpu"))
    assert tuple(cache[0].ssm_state.shape) == (2, 4, 8, 8)
    assert not cache[0].is_empty()
    cache.clear()
    assert cache[0].is_empty()
