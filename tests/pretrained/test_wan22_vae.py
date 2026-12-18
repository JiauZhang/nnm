import tempfile
from pathlib import Path

import pytest
import torch

from conippets.config import Config
from nnm.models.wan22.vae import Wan22VAE

REPO = "Wan-AI/Wan2.2-TI2V-5B"


def vae_config():
    return Config(
        **{
            "dim": 160,
            "dec_dim": 256,
            "z_dim": 48,
            "dim_mult": [1, 2, 4, 4],
            "num_res_blocks": 2,
            "temperal_downsample": [False, True, True],
            "dropout": 0.0,
            "latents_mean": [
                -0.2289,
                -0.0052,
                -0.1323,
                -0.2339,
                -0.2799,
                0.0174,
                0.1838,
                0.1557,
                -0.1382,
                0.0542,
                0.2813,
                0.0891,
                0.157,
                -0.0098,
                0.0375,
                -0.1825,
                -0.2246,
                -0.1207,
                -0.0698,
                0.5109,
                0.2665,
                -0.2108,
                -0.2158,
                0.2502,
                -0.2055,
                -0.0322,
                0.1109,
                0.1567,
                -0.0729,
                0.0899,
                -0.2799,
                -0.123,
                -0.0313,
                -0.1649,
                0.0117,
                0.0723,
                -0.2839,
                -0.2083,
                -0.052,
                0.3748,
                0.0152,
                0.1957,
                0.1433,
                -0.2944,
                0.3573,
                -0.0548,
                -0.1681,
                -0.0667,
            ],
            "latents_std": [
                0.4765,
                1.0364,
                0.4514,
                1.1677,
                0.5313,
                0.499,
                0.4818,
                0.5013,
                0.8158,
                1.0344,
                0.5894,
                1.0901,
                0.6885,
                0.6165,
                0.8454,
                0.4978,
                0.5759,
                0.3523,
                0.7135,
                0.6804,
                0.5833,
                1.4146,
                0.8986,
                0.5659,
                0.7069,
                0.5338,
                0.4889,
                0.4917,
                0.4069,
                0.4999,
                0.6866,
                0.4093,
                0.5709,
                0.6065,
                0.6415,
                0.4944,
                0.5726,
                1.2042,
                0.5458,
                1.6887,
                0.3971,
                1.06,
                0.3943,
                0.5537,
                0.5444,
                0.4089,
                0.7468,
                0.7744,
            ],
        }
    )


@pytest.fixture(scope="module")
def checkpoint(model_path):
    if model_path:
        path = Path(model_path) / "Wan2.2_VAE.pth"
    else:
        huggingface_hub = pytest.importorskip("huggingface_hub")
        path = huggingface_hub.hf_hub_download(REPO, "Wan2.2_VAE.pth")
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    return state.get("state_dict", state)


@pytest.mark.pretrained
def test_real_checkpoint_loads_without_missing_or_extra_tensors(checkpoint):
    with torch.device("meta"):
        model = Wan22VAE(vae_config())
    expected = set(model.state_dict())
    missing = sorted(expected - set(checkpoint))
    unexpected = sorted(set(checkpoint) - expected)
    print(f"TENSORS model={len(expected)} checkpoint={len(checkpoint)} missing={len(missing)} unexpected={len(unexpected)}")
    for name in missing[:10]:
        print("MISSING", name)
    for name in unexpected[:10]:
        print("UNEXPECTED", name)
    assert not missing and not unexpected


@pytest.mark.pretrained
def test_encode_produces_normalised_latents_and_decode_returns_video(checkpoint):
    model = Wan22VAE(vae_config()).eval()
    model.load_state_dict(checkpoint, strict=True)
    video = torch.rand(1, 3, 9, 64, 64) * 2 - 1
    with torch.no_grad():
        latents = model.encode(video)
        recon = model.decode(latents)
    print(f"LATENTS shape={tuple(latents.shape)} mean={float(latents.mean()):.3f} std={float(latents.std()):.3f}")
    print(f"RECON shape={tuple(recon.shape)} mse={float(((recon - video) ** 2).mean()):.4f}")
    assert tuple(recon.shape) == (1, 3, 9, 64, 64)
    assert abs(float(latents.mean())) < 0.5


def fetch_light_decoder(model_path):
    if model_path:
        candidate = Path(model_path) / "lightvae" / "decoder.safetensors"
        if candidate.exists():
            return str(candidate)
        candidate = Path(model_path) / "decoder.safetensors"
        if candidate.exists():
            return str(candidate)
    import urllib.request

    target = Path(tempfile.mkdtemp()) / "decoder.safetensors"
    url = "https://modelscope.cn/models/GensPI/Vidu-S3/resolve/master/lightvae/decoder.safetensors"
    urllib.request.urlretrieve(url, target)
    return str(target)


@pytest.mark.pretrained
def test_lightvae_decoder_loads_real_student_weights(model_path):
    from safetensors.torch import load_file

    from nnm.models.wan22.vae import Wan22LightDecoder

    config = Config(
        **{
            "dim": 160,
            "dec_dim": 64,
            "z_dim": 48,
            "dim_mult": [1, 2, 4, 4],
            "num_res_blocks": 2,
            "temperal_downsample": [False, True, True],
            "dropout": 0.0,
            "latents_mean": [
                -0.2289,
                -0.0052,
                -0.1323,
                -0.2339,
                -0.2799,
                0.0174,
                0.1838,
                0.1557,
                -0.1382,
                0.0542,
                0.2813,
                0.0891,
                0.157,
                -0.0098,
                0.0375,
                -0.1825,
                -0.2246,
                -0.1207,
                -0.0698,
                0.5109,
                0.2665,
                -0.2108,
                -0.2158,
                0.2502,
                -0.2055,
                -0.0322,
                0.1109,
                0.1567,
                -0.0729,
                0.0899,
                -0.2799,
                -0.123,
                -0.0313,
                -0.1649,
                0.0117,
                0.0723,
                -0.2839,
                -0.2083,
                -0.052,
                0.3748,
                0.0152,
                0.1957,
                0.1433,
                -0.2944,
                0.3573,
                -0.0548,
                -0.1681,
                -0.0667,
            ],
            "latents_std": [
                0.4765,
                1.0364,
                0.4514,
                1.1677,
                0.5313,
                0.499,
                0.4818,
                0.5013,
                0.8158,
                1.0344,
                0.5894,
                1.0901,
                0.6885,
                0.6165,
                0.8454,
                0.4978,
                0.5759,
                0.3523,
                0.7135,
                0.6804,
                0.5833,
                1.4146,
                0.8986,
                0.5659,
                0.7069,
                0.5338,
                0.4889,
                0.4917,
                0.4069,
                0.4999,
                0.6866,
                0.4093,
                0.5709,
                0.6065,
                0.6415,
                0.4944,
                0.5726,
                1.2042,
                0.5458,
                1.6887,
                0.3971,
                1.06,
                0.3943,
                0.5537,
                0.5444,
                0.4089,
                0.7468,
                0.7744,
            ],
            "pruning_rate": 0.75,
            "source_vae": "Wan-AI/Wan2.2-TI2V-5B",
        }
    )
    state = load_file(fetch_light_decoder(model_path))
    with torch.device("meta"):
        skeleton = Wan22LightDecoder(config)
    expected = set(skeleton.state_dict())
    ema = {"model_ema." + f"ae.student.{key}".replace(".", ""): key for key in expected}
    missing = sorted(expected - {ema[key] for key in state if key in ema})
    print(
        f"LIGHTVAE expected={len(expected)} checkpoint={len(state)} mapped={sum(1 for key in state if key in ema)} missing={len(missing)}"
    )
    mapped = {ema[key]: value for key, value in state.items() if key in ema}
    model = Wan22LightDecoder(config)
    model.load_state_dict(mapped, strict=True)
    model.eval()
    latents = torch.randn(1, 48, 1, 4, 4)
    with torch.no_grad():
        video = model.decode(latents)
    print(f"LIGHTVAE decode shape={tuple(video.shape)} std={float(video.std()):.4f} finite={bool(torch.isfinite(video).all())}")
    assert not missing
    assert tuple(video.shape[:2]) == (1, 3)
    assert torch.isfinite(video).all()
