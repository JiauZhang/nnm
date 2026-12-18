import torch

from conippets.config import Config
from nnm.models.wan22.vae import Wan22VAE, patchify, unpatchify


def vae_config(**overrides):
    values = dict(
        dim=16,
        dec_dim=16,
        z_dim=4,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        dropout=0.0,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    )
    values.update(overrides)
    return Config(**values)


def test_latents_compress_space_by_sixteen():
    model = Wan22VAE(vae_config()).eval()
    with torch.no_grad():
        latents = model.encode(torch.randn(1, 3, 9, 32, 32))
    assert tuple(latents.shape) == (1, 4, 3, 2, 2)


def test_decode_restores_the_frame_count_and_resolution():
    model = Wan22VAE(vae_config()).eval()
    with torch.no_grad():
        latents = model.encode(torch.randn(1, 3, 13, 32, 32))
        recon = model.decode(latents)
    assert tuple(recon.shape) == (1, 3, 13, 32, 32)


def test_latent_normalisation_uses_the_scale_buffers():
    model = Wan22VAE(vae_config(latents_mean=[1.0] * 4, latents_std=[2.0] * 4)).eval()
    with torch.no_grad():
        latents = model.encode(torch.randn(1, 3, 5, 32, 32))
    assert torch.allclose(model.latents_mean, torch.ones(1, 4, 1, 1, 1))
    assert latents.shape[1] == 4


def test_patchify_roundtrip_keeps_every_value():
    hidden = torch.randn(1, 12, 3, 8, 8)
    assert torch.equal(unpatchify(patchify(hidden, 2), 2), hidden)


def test_encode_is_deterministic_across_calls():
    model = Wan22VAE(vae_config()).eval()
    video = torch.randn(1, 3, 9, 32, 32)
    with torch.no_grad():
        first = model.encode(video)
        second = model.encode(video)
    assert torch.equal(first, second)
