import torch

from conippets.config import Config
from nnm.models.dac import DacAudioVAE


def dac_config(**overrides):
    values = dict(
        io_channels=2,
        latent_dim=64,
        d_model=64,
        strides=[4, 5, 6, 8],
        encoder_latent=128,
        channels=512,
        rates=[8, 6, 5, 4],
        norm_latents=False,
    )
    values.update(overrides)
    return Config(**values)


def test_encoder_downsamples_by_stride_product():
    model = DacAudioVAE(dac_config()).eval()
    with torch.no_grad():
        latents = model.encode(torch.randn(1, 2, 1920))
    assert tuple(latents.shape) == (1, 64, 2)


def test_decoder_restores_audio_length():
    model = DacAudioVAE(dac_config()).eval()
    with torch.no_grad():
        latents = model.encode(torch.randn(1, 2, 1920))
        audio = model.decode(latents)
    assert tuple(audio.shape) == (1, 2, latents.shape[-1] * 960 - 4)


def test_latent_normalisation_roundtrip():
    model = DacAudioVAE(dac_config(norm_latents=True, latents_mean=[0.0] * 64, latents_var=[4.0] * 64)).eval()
    with torch.no_grad():
        latents = model.encode(torch.randn(1, 2, 960))
    assert float(latents.std()) > 0.0
    with torch.no_grad():
        audio = model.decode(latents)
    assert audio.shape[0] == 1 and audio.shape[1] == 2
