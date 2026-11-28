import torch
from conippets.config import Config

from nnm.models.hifigan import HiFiGAN


def build_model(**overrides):
    config = Config(
        model_in_dim=80,
        upsample_initial_channel=64,
        upsample_rates=[8, 8, 2, 2],
        upsample_kernel_sizes=[16, 16, 4, 4],
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        **overrides,
    )
    torch.manual_seed(0)
    return HiFiGAN(config).eval()


def test_output_length_matches_upsampling_product():
    model = build_model()
    mel = torch.randn(2, 80, 17)
    with torch.no_grad():
        audio = model(mel)
    expected = 17 * 8 * 8 * 2 * 2
    assert tuple(audio.shape) == (2, 1, expected)
    assert model.output_length(17) == expected


def test_output_is_bounded_and_deterministic():
    model = build_model()
    mel = torch.randn(1, 80, 9)
    with torch.no_grad():
        first = model(mel)
        second = model(mel)
    assert torch.equal(first, second)
    assert float(first.abs().max()) <= 1.0


def test_resblock_bank_size_follows_upsample_layers():
    model = build_model()
    assert len(model.resblocks) == model.num_upsamples * model.num_kernels
    assert len(model.ups) == model.num_upsamples
