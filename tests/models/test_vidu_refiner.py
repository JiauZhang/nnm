import torch

from conippets.config import Config
from nnm.models.vidu.refiner import Int8Linear, LatentUpscaler, RefinerBlock, ViduS3DenseRefiner


def refiner_config(**overrides):
    values = dict(
        hidden_size=128,
        num_attention_heads=2,
        num_layers=1,
        ffn_hidden_size=64,
        video_channels=8,
        dac_channels=64,
        upscaler_channels=32,
        upscaler_blocks=1,
        task="avatar",
        rope_interpolate_factor=8.0,
    )
    values.update(overrides)
    return Config(**values)


def test_int8_linear_dequantizes_groupwise():
    layer = Int8Linear(8, 4, group_size=4)
    with torch.no_grad():
        layer.weight.copy_(torch.arange(32, dtype=torch.int8).view(4, 8) - 16)
        layer.weight_scale.copy_(torch.tensor([[0.5, 1.0], [2.0, 0.25], [1.0, 1.0], [0.5, 0.5]]))
    weight = layer.dequantize()
    expected = layer.weight[0, :4].float() * 0.5
    assert torch.allclose(weight[0, :4], expected)
    assert torch.allclose(weight[2, 4:], layer.weight[2, 4:].float() * 1.0)
    hidden = torch.randn(3, 8)
    assert torch.allclose(layer(hidden), hidden @ weight.T, atol=1e-5)


def test_velocity_shapes_with_and_without_audio():
    model = ViduS3DenseRefiner(refiner_config()).eval()
    state = torch.randn(1, 8, 2, 4, 4)
    audio = torch.randn(1, 64, 5)
    with torch.no_grad():
        with_audio = model.velocity(state, audio)
        video_only = model.velocity(state)
    assert tuple(with_audio.shape) == (1, 8, 2, 4, 4)
    assert tuple(video_only.shape) == (1, 8, 2, 4, 4)
    assert not torch.allclose(with_audio, video_only)


def test_selector_uses_the_refinement_embedding_after_the_head_frame():
    model = ViduS3DenseRefiner(refiner_config()).eval()
    selector, _, _ = model.positions(3, 2, 2, 5)
    assert selector.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]


def test_refine_upscales_twice_and_tracks_state():
    model = ViduS3DenseRefiner(refiner_config()).eval()
    state = torch.randn(1, 8, 1, 4, 4)
    audio = torch.randn(1, 64, 5)
    with torch.no_grad():
        first = model.refine(state, audio, seed=3)
    assert tuple(first.shape) == (1, 8, 1, 8, 8)
    assert model.next_start == 1
    with torch.no_grad():
        second = model.refine(torch.randn(1, 8, 1, 4, 4), audio, seed=3, latent_start=1)
    assert tuple(second.shape) == (1, 8, 1, 8, 8)


def test_latent_upscaler_preserves_channels_and_doubles_space():
    upscaler = LatentUpscaler(8, 32, 1).eval()
    hidden = torch.randn(1, 8, 2, 4, 4)
    with torch.no_grad():
        output = upscaler(hidden)
    assert tuple(output.shape) == (1, 8, 2, 8, 8)


def test_block_adaln_modulation_covers_both_timesteps():
    block = RefinerBlock(128, 2, 64, avatar=True)
    embeddings = (torch.randn(1, 128), torch.randn(1, 128))
    block.precompute_adaln(embeddings)
    assert tuple(block.x_modulation.shape) == (2, 4, 128)
    assert tuple(block.a_modulation.shape) == (4, 128)
    assert float(block.a_modulation[0, 0]) > 0
