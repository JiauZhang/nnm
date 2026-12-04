import pytest
import torch

from nnm.models.paddle_ocr.det import PPOCRV6DetIntraclass, PPOCRV6DetRSEFPN
from nnm.models.paddle_ocr.rec import PPOCRV6RecConv, PPOCRV6RecSVTR

pytestmark = pytest.mark.pretrained

CASES = [
    ("pp-ocrv6-small-det", PPOCRV6DetRSEFPN),
    ("pp-ocrv6-tiny-det", PPOCRV6DetRSEFPN),
    ("pp-ocrv6-medium-det", PPOCRV6DetIntraclass),
    ("pp-ocrv6-small-rec", PPOCRV6RecSVTR),
    ("pp-ocrv6-medium-rec", PPOCRV6RecSVTR),
    ("pp-ocrv6-tiny-rec", PPOCRV6RecConv),
]


@pytest.mark.parametrize("repo, nnm_cls", CASES)
def test_from_pretrained(repo, nnm_cls, local_weights_root):
    model = nnm_cls.from_pretrained(str(local_weights_root / repo), weights={"device": "cpu"}).eval()
    params = sum(p.numel() for p in model.parameters())
    assert params > 0
    with torch.no_grad():
        if "det" in repo:
            output = model(torch.randn(1, 3, 128, 128))
            assert output.shape[1] == 1
        else:
            output = model(torch.randn(1, 3, 48, 320))
            assert output.shape[0] == 1
