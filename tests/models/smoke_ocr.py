import torch

from tests.models.paddle_ocr_configs import (
    det_intraclass_config,
    det_rse_fpn_config,
    doclayout_config,
    rec_conv_config,
    rec_svtr_config,
)
from tests.models.smoke_registry import SmokeCase, from_config, shape
from tests.models.test_minicpm_ocr import tiny_config
from tests.models.test_vl_ocr import vl_config


def check_doclayout(model, output):
    assert tuple(output["logits"].shape) == (1, 4, 3)
    assert tuple(output["warp_params"].shape) == (1, 5)


CASES = [
    SmokeCase(
        "minicpm-ocr",
        "text",
        from_config("nnm.models.minicpm_ocr.model", "MiniCPMOcrModel", tiny_config),
        lambda: (torch.randint(1, 90, (2, 9)),),
        shape(2, 9, 100),
    ),
    SmokeCase(
        "pp-ocrv6",
        "det-rse-fpn",
        from_config("nnm.models.paddle_ocr.det", "PPOCRV6DetRSEFPN", det_rse_fpn_config),
        lambda: (torch.randn(1, 3, 64, 64),),
        shape(1, 1, 60, 60),
    ),
    SmokeCase(
        "pp-ocrv6",
        "det-intraclass",
        from_config("nnm.models.paddle_ocr.det", "PPOCRV6DetIntraclass", det_intraclass_config),
        lambda: (torch.randn(1, 3, 64, 64),),
        shape(1, 1, 60, 60),
    ),
    SmokeCase(
        "pp-ocrv6",
        "rec-conv",
        from_config("nnm.models.paddle_ocr.rec", "PPOCRV6RecConv", rec_conv_config),
        lambda: (torch.randn(1, 3, 64, 128),),
        shape(1, 4, 50),
    ),
    SmokeCase(
        "pp-ocrv6",
        "rec-svtr",
        from_config("nnm.models.paddle_ocr.rec", "PPOCRV6RecSVTR", rec_svtr_config),
        lambda: (torch.randn(1, 3, 64, 128),),
        shape(1, 4, 50),
    ),
    SmokeCase(
        "pp-doclayout",
        "v4",
        from_config("nnm.models.paddle_ocr.layout.model", "PPDocLayoutV4", doclayout_config),
        lambda: (torch.randn(1, 3, 64, 64),),
        check_doclayout,
    ),
    SmokeCase(
        "paddleocr-vl",
        "vl",
        from_config("nnm.models.paddle_ocr.vl.model", "PaddleOCRVL", vl_config),
        lambda: (torch.randint(6, 200, (1, 8)),),
        shape(1, 8, 200),
    ),
]
