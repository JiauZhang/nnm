from nnm.models.paddle_ocr.det import PPOCRV6DetIntraclass, PPOCRV6DetRSEFPN
from nnm.models.paddle_ocr.hgnet import HGNetV2
from nnm.models.paddle_ocr.layout.model import PPDocLayoutV4
from nnm.models.paddle_ocr.pp_lcnet import PPLCNetV4
from nnm.models.paddle_ocr.rec import PPOCRV6RecConv, PPOCRV6RecSVTR
from nnm.models.paddle_ocr.vl.model import PaddleOCRVL

__all__ = [
    "HGNetV2",
    "PPLCNetV4",
    "PPDocLayoutV4",
    "PPOCRV6DetIntraclass",
    "PPOCRV6DetRSEFPN",
    "PPOCRV6RecConv",
    "PPOCRV6RecSVTR",
    "PaddleOCRVL",
]
