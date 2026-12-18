import torch

from conippets.config import Config
from nnm.models.wan22.dit import Wan22Model, rope_apply, rope_params, sinusoidal_embedding_1d


def wan_config(**overrides):
    values = dict(
        patch_size=(1, 2, 2),
        text_len=8,
        in_dim=8,
        out_dim=8,
        dim=32,
        ffn_dim=64,
        freq_dim=16,
        text_dim=16,
        num_heads=4,
        num_layers=2,
        eps=1e-6,
    )
    values.update(overrides)
    return Config(**values)


def test_output_matches_latent_shape():
    model = Wan22Model(wan_config()).eval()
    latent = torch.randn(1, 8, 2, 8, 8)
    context = torch.randn(1, 5, 16)
    with torch.no_grad():
        output = model(latent, torch.tensor([0.5]), context)
    assert tuple(output.shape) == (1, 8, 2, 8, 8)
    assert torch.isfinite(output).all()


def test_timestep_changes_the_velocity():
    torch.manual_seed(0)
    model = Wan22Model(wan_config()).eval()
    latent = torch.randn(1, 8, 2, 4, 4)
    context = torch.randn(1, 3, 16)
    with torch.no_grad():
        first = model(latent, torch.tensor([0.1]), context)
        second = model(latent, torch.tensor([0.9]), context)
    assert not torch.allclose(first, second)


def test_context_is_padded_with_zeros_to_text_len():
    torch.manual_seed(0)
    model = Wan22Model(wan_config()).eval()
    latent = torch.randn(1, 8, 1, 4, 4)
    short = torch.randn(1, 3, 16)
    explicit = torch.cat([short, torch.zeros(1, 2, 16)], dim=1)
    with torch.no_grad():
        compact = model(latent, torch.tensor([0.4]), short)
        padded = model(latent, torch.tensor([0.4]), explicit)
    assert torch.allclose(compact, padded, atol=1e-5)


def test_rope_rotation_preserves_norms_and_orientation():
    freqs = torch.cat([rope_params(8, 8) for _ in range(3)], dim=1)
    hidden = torch.randn(1, 8, 2, 24)
    grids = torch.tensor([[2, 2, 2]])
    rotated = rope_apply(hidden, grids, freqs)
    assert rotated.shape == hidden.shape
    assert torch.allclose(rotated.norm(dim=-1), hidden.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(rotated, hidden)
    # the first token sits at (t, h, w) = (0, 0, 0), so its rotation is the identity
    assert torch.allclose(rotated[0, 0], hidden[0, 0], atol=1e-6)


def test_time_embedding_uses_cos_then_sin():
    embedding = sinusoidal_embedding_1d(8, torch.tensor([1.0]))
    half = 1.0 / (10000 ** (torch.arange(4).double() / 4))
    assert torch.allclose(embedding[0, :4], torch.cos(half))
    assert torch.allclose(embedding[0, 4:], torch.sin(half))
