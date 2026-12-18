import torch

from conippets.config import Config
from nnm.models.presnet import PResNet


def build(depth):
    return PResNet(Config(depth=depth, depth_mult=1.0, return_idx=[1, 2, 3], freeze_at=-1)).eval()


def test_r18_strides_and_channels():
    with torch.no_grad():
        output = build(18)(torch.randn(1, 3, 320, 320))
    assert [tuple(feature.shape) for feature in output] == [(1, 128, 40, 40), (1, 256, 20, 20), (1, 512, 10, 10)]


def test_r50_strides_and_channels():
    with torch.no_grad():
        output = build(50)(torch.randn(1, 3, 64, 64))
    assert [tuple(feature.shape) for feature in output] == [(1, 512, 8, 8), (1, 1024, 4, 4), (1, 2048, 2, 2)]


def test_freeze_at_freezes_stem_and_leading_stages():
    model = PResNet(Config(depth=18, depth_mult=1.0, return_idx=[1, 2, 3], freeze_at=1))
    assert not any(parameter.requires_grad for parameter in model.stem.parameters())
    assert not any(parameter.requires_grad for parameter in model.stages[0].parameters())
    assert all(parameter.requires_grad for parameter in model.stages[1].parameters())
