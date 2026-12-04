import pytest
import torch

from nnm.models.paddle_ocr.det import PPOCRV6DetIntraclass, PPOCRV6DetRSEFPN
from nnm.models.paddle_ocr.pp_lcnet import PPLCNetV4
from nnm.models.paddle_ocr.rec import PPOCRV6RecConv, PPOCRV6RecSVTR
from tests.models.paddle_ocr_configs import (
    det_intraclass_config,
    det_rse_fpn_config,
    lcnet_config,
    rec_conv_config,
    rec_svtr_config,
)


@pytest.mark.parametrize(
    "cls, config, shape, expected",
    [
        (PPOCRV6DetRSEFPN, det_rse_fpn_config(), (2, 3, 64, 64), (2, 1, 60, 60)),
        (PPOCRV6DetIntraclass, det_intraclass_config(), (2, 3, 64, 64), (2, 1, 60, 60)),
        (PPOCRV6RecConv, rec_conv_config(), (2, 3, 64, 128), (2, 4, 50)),
        (PPOCRV6RecSVTR, rec_svtr_config(), (2, 3, 64, 128), (2, 4, 50)),
    ],
)
def test_forward(cls, config, shape, expected):
    model = cls(config).eval()
    with torch.no_grad():
        output = model(torch.randn(*shape))
    assert tuple(output.shape) == expected


def test_backbone_exposes_stage_channels():
    backbone = PPLCNetV4(lcnet_config())
    assert backbone.out_channels == [16, 32, 64, 128]
    with torch.no_grad():
        features = backbone(torch.randn(1, 3, 64, 64))
    assert [tuple(feature.shape[1:]) for feature in features] == [
        (16, 16, 16),
        (32, 8, 8),
        (64, 4, 4),
        (128, 2, 2),
    ]
