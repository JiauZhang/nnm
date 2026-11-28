from types import SimpleNamespace

import torch

from nnm.cache import Cache
from nnm.models.rwkv7 import Rwkv7LM


def tiny_config(**overrides):
    config = SimpleNamespace(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_heads=4,
        head_dim=8,
        intermediate_size=64,
        norm_eps=1e-5,
        norm_bias=True,
        decay_low_rank_dim=4,
        a_low_rank_dim=4,
        gate_low_rank_dim=4,
        v_low_rank_dim=4,
        wkv_state_dtype="float32",
        tie_word_embeddings=True,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_forward_shape_and_layer_types():
    config = tiny_config()
    model = Rwkv7LM(config).eval()
    input_ids = torch.randint(0, config.vocab_size, (2, 6))

    with torch.no_grad():
        logits = model(input_ids)

    assert logits.shape == (2, 6, config.vocab_size)
    assert config.layer_types == ["rwkv", "rwkv"]


def test_incremental_decoding_matches_the_full_pass():
    config = tiny_config()
    model = Rwkv7LM(config).eval()
    input_ids = torch.randint(0, config.vocab_size, (2, 9))

    with torch.no_grad():
        full = model(input_ids)
        cache = Cache.from_config(config, max_seq_length=16)
        chunks = [
            model(input_ids[:, :4], cache=cache),
            model(input_ids[:, 4:7], cache=cache),
            model(input_ids[:, 7:], cache=cache),
        ]
        merged = torch.cat(chunks, dim=1)

    assert torch.allclose(merged, full, atol=1e-5)


def test_cache_carries_v_first_across_calls():
    config = tiny_config()
    model = Rwkv7LM(config).eval()
    input_ids = torch.randint(0, config.vocab_size, (1, 5))

    with torch.no_grad():
        cache = Cache.from_config(config, max_seq_length=8)
        model(input_ids, cache=cache)
        v_first = cache.shared["v_first"]
        assert v_first.shape == (1, 5, config.hidden_size)

        model(input_ids[:, :1], cache=Cache.from_config(config, max_seq_length=8))
        cache.clear()
        assert cache.shared == {}


def test_clear_restarts_the_sequence():
    config = tiny_config()
    model = Rwkv7LM(config).eval()
    input_ids = torch.randint(0, config.vocab_size, (1, 6))

    with torch.no_grad():
        cache = Cache.from_config(config, max_seq_length=8)
        first = model(input_ids, cache=cache)
        cache.clear()
        second = model(input_ids, cache=cache)

    assert torch.allclose(first, second, atol=1e-6)
