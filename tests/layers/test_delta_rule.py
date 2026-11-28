from types import SimpleNamespace

import torch

from nnm.layers.delta_rule import (
    DeltaNet,
    GatedDeltaNet,
    GatedDeltaNet2,
    KimiDeltaAttention,
    delta_chunked,
    delta_recurrent,
    l2norm,
)


def tiny_config(**overrides):
    config = SimpleNamespace(hidden_size=32, num_heads=4, head_dim=8, conv_size=4)
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def build(layer_cls):
    torch.manual_seed(0)
    return layer_cls(tiny_config()).eval()


def test_shapes_and_state():
    for layer_cls in (DeltaNet, GatedDeltaNet, KimiDeltaAttention, GatedDeltaNet2):
        layer = build(layer_cls)
        x = torch.randn(2, 5, 32)
        with torch.no_grad():
            y, conv_state, state = layer(x)
        assert y.shape == x.shape, layer_cls.__name__
        assert conv_state.shape[-1] == layer.conv_size - 1, layer_cls.__name__
        assert state.shape == (2, 4, 8, 8), layer_cls.__name__


def test_incremental_decoding_matches_the_full_pass():
    for layer_cls in (DeltaNet, GatedDeltaNet, KimiDeltaAttention, GatedDeltaNet2):
        layer = build(layer_cls)
        x = torch.randn(2, 7, 32)
        with torch.no_grad():
            full, _, _ = layer(x)
            conv_state = None
            state = None
            pieces = []
            for start, stop in ((0, 3), (3, 4), (4, 7)):
                out, conv_state, state = layer(x[:, start:stop], conv_state=conv_state, recurrent_state=state)
                pieces.append(out)
            merged = torch.cat(pieces, dim=1)
        assert torch.allclose(merged, full, atol=1e-5), layer_cls.__name__


def test_future_tokens_do_not_leak_backwards():
    for layer_cls in (DeltaNet, GatedDeltaNet, KimiDeltaAttention, GatedDeltaNet2):
        layer = build(layer_cls)
        x = torch.randn(1, 6, 32)
        altered = x.clone()
        altered[:, 4:] += 3.0
        with torch.no_grad():
            a, _, _ = layer(x)
            b, _, _ = layer(altered)
        assert torch.allclose(a[:, :4], b[:, :4], atol=1e-6), layer_cls.__name__


def test_chunked_matches_recurrent_across_chunk_sizes():
    torch.manual_seed(3)
    q = l2norm(torch.randn(2, 9, 4, 8))
    k = l2norm(torch.randn(2, 9, 4, 8))
    v = torch.randn(2, 9, 4, 8)
    beta = torch.rand(2, 9, 4)
    scalar_decay = torch.rand(2, 9, 4) * 0.5 + 0.5
    vector_decay = torch.rand(2, 9, 4, 8) * 0.4 + 0.6
    for decay in (None, scalar_decay, vector_decay):
        expected, state = delta_recurrent(q, k, v, beta, decay=decay)
        for chunk_size in (1, 2, 4, 9, 16):
            actual, actual_state = delta_chunked(q, k, v, beta, decay, chunk_size=chunk_size)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
            torch.testing.assert_close(actual_state, state, atol=1e-5, rtol=0)


def test_chunked_matches_recurrent_with_vector_write_gate():
    torch.manual_seed(4)
    q = l2norm(torch.randn(2, 8, 4, 8))
    k = l2norm(torch.randn(2, 8, 4, 8))
    v = torch.randn(2, 8, 4, 8)
    write = torch.rand(2, 8, 4, 8)
    erase = torch.rand(2, 8, 4, 8)
    decay = torch.rand(2, 8, 4, 8) * 0.4 + 0.6
    expected, state = delta_recurrent(q, k, v, write, decay=decay, erase=erase)
    for chunk_size in (1, 3, 8):
        actual, actual_state = delta_chunked(q, k, v, write, decay, erase, chunk_size=chunk_size)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
        torch.testing.assert_close(actual_state, state, atol=1e-5, rtol=0)


def test_chunk_size_does_not_change_layer_output():
    for layer_cls in (DeltaNet, GatedDeltaNet, KimiDeltaAttention, GatedDeltaNet2):
        torch.manual_seed(0)
        small = layer_cls(tiny_config(delta_chunk_size=2)).eval()
        torch.manual_seed(0)
        single = layer_cls(tiny_config(delta_chunk_size=1)).eval()
        x = torch.randn(2, 7, 32)
        with torch.no_grad():
            a, _, state_a = small(x)
            b, _, state_b = single(x)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
        torch.testing.assert_close(state_a, state_b, atol=1e-5, rtol=0)
