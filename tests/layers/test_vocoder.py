import torch

from nnm.layers.activation import SnakeBeta
from nnm.layers.conv import CausalConvNeXtBlock
from nnm.layers.vocoder import VocoderResidualUnit, VocoderUpsampleBlock


def test_upsample_block_state_dict_layout():
    block = VocoderUpsampleBlock(8, 4, stride=2, activation=SnakeBeta)
    keys = list(block.state_dict())

    assert any(key.startswith("block.0.alpha") for key in keys)
    assert any(key.startswith("block.1.conv.") for key in keys)
    assert any(key.startswith("block.2.act1.alpha") for key in keys)
    assert any(key.startswith("block.2.conv1.conv.") for key in keys)


def test_upsample_block_scales_the_length():
    block = VocoderUpsampleBlock(8, 4, stride=2, activation=SnakeBeta)
    hidden = torch.randn(2, 8, 5)

    out = block(hidden)

    assert out.shape == (2, 4, 10)


def test_residual_unit_is_identity_when_zeroed():
    unit = VocoderResidualUnit(4, dilation=3, activation=SnakeBeta)
    for parameter in unit.parameters():
        torch.nn.init.zeros_(parameter)
    hidden = torch.randn(2, 4, 7)

    out = unit(hidden)

    assert out.shape == hidden.shape
    assert torch.allclose(out, hidden)


def test_residual_unit_keeps_dilated_kernels():
    unit = VocoderResidualUnit(4, dilation=3, activation=SnakeBeta)
    assert unit.conv1.kernel_size == 7 * 3 - 2
    assert unit.conv2.kernel_size == 1


def test_convnext_block_is_causal():
    block = CausalConvNeXtBlock(8).eval()
    hidden = torch.randn(1, 8, 6)
    altered = hidden.clone()
    altered[:, :, 4:] += 2.0

    with torch.no_grad():
        a = block(hidden)
        b = block(altered)

    assert torch.allclose(a[:, :, :4], b[:, :, :4], atol=1e-6)
