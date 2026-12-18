import torch

from conippets.config import Config
from nnm.models.qwen4.vision import Qwen4VisionModel


def vision_config():
    return Config(
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        depth=2,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=16,
        num_position_embeddings=64,
        hidden_act="gelu_pytorch_tanh",
        rope_parameters={"rope_theta": 10000.0, "rope_type": "axial"},
    )


def test_merger_reduces_tokens_by_merge_area():
    model = Qwen4VisionModel(vision_config()).eval()
    grid = torch.tensor([[1, 8, 8]])
    pixels = torch.randn(64, 3 * 2 * 16 * 16)
    with torch.no_grad():
        output = model(pixels, grid)
    assert tuple(output.shape) == (16, 16)


def test_video_doubles_tokens_over_frames():
    model = Qwen4VisionModel(vision_config()).eval()
    grid = torch.tensor([[2, 8, 8]])
    pixels = torch.randn(128, 3 * 2 * 16 * 16)
    with torch.no_grad():
        output = model(pixels, grid)
    assert tuple(output.shape) == (32, 16)
