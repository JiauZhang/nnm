from types import SimpleNamespace

import torch

from nnm.layers.rwkv import Rwkv7ChannelMix, Rwkv7TimeMix


def tiny_config(**overrides):
    config = SimpleNamespace(
        hidden_size=32,
        num_heads=4,
        head_dim=8,
        intermediate_size=64,
        decay_low_rank_dim=4,
        a_low_rank_dim=4,
        gate_low_rank_dim=4,
        v_low_rank_dim=4,
        norm_eps=1e-5,
        wkv_state_dtype="float32",
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_time_mix_shapes_and_state():
    config = tiny_config()
    layer = Rwkv7TimeMix(config, layer_idx=0)
    x = torch.randn(2, 5, config.hidden_size)

    y, v_first, shift_state, wkv_state = layer(x)

    assert y.shape == x.shape
    assert v_first.shape == x.shape
    assert shift_state.shape == (2, config.hidden_size)
    assert torch.equal(shift_state, x[:, -1])
    assert wkv_state.shape == (2, config.num_heads, config.head_dim, config.head_dim)
    assert wkv_state.dtype == torch.float32


def test_incremental_decoding_matches_the_full_pass():
    config = tiny_config()
    layer = Rwkv7TimeMix(config, layer_idx=1).eval()
    x = torch.randn(2, 9, config.hidden_size)
    v_first = torch.randn(2, 1, config.hidden_size)

    with torch.no_grad():
        full, _, _, _ = layer(x, v_first=v_first)

        shift_state = None
        wkv_state = None
        chunks = []
        for start, stop in ((0, 4), (4, 7), (7, 9)):
            out, _, shift_state, wkv_state = layer(
                x[:, start:stop],
                v_first=v_first,
                shift_state=shift_state,
                wkv_state=wkv_state,
            )
            chunks.append(out)

        merged = torch.cat(chunks, dim=1)

    assert torch.allclose(merged, full, atol=1e-6)


def test_v_first_is_produced_by_layer_zero_and_consumed_after():
    config = tiny_config()
    first = Rwkv7TimeMix(config, layer_idx=0)
    second = Rwkv7TimeMix(config, layer_idx=1)
    x = torch.randn(2, 3, config.hidden_size)

    _, v_first, _, _ = first(x)
    assert v_first is not None

    with torch.no_grad():
        out, carried, _, _ = second(x, v_first=v_first)
    assert torch.equal(carried, v_first)
    assert out.shape == x.shape


def test_layer_zero_registers_v_lora_as_buffer():
    config = tiny_config()
    first = Rwkv7TimeMix(config, layer_idx=0)
    second = Rwkv7TimeMix(config, layer_idx=1)

    assert "v1" in dict(first.named_buffers())
    assert "v1" not in dict(first.named_parameters())
    assert "v1" in dict(second.named_parameters())


def test_channel_mix_keeps_shift_state():
    config = tiny_config()
    mix = Rwkv7ChannelMix(config)
    x = torch.randn(2, 4, config.hidden_size)

    out, shift_state = mix(x)

    assert out.shape == x.shape
    assert torch.equal(shift_state, x[:, -1])

    _, next_shift = mix(x[:, :1], shift_state=shift_state)
    assert torch.equal(next_shift, x[:, 0])
