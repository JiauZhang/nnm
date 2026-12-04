import pytest
import torch

from nnm.models.paddle_ocr.layout.model import PPDocLayoutV4

pytestmark = pytest.mark.pretrained


def test_from_pretrained(local_weights_root):
    model = PPDocLayoutV4.from_pretrained(str(local_weights_root / "pp-doclayout-v4"), weights={"device": "cpu"}).eval()
    params = sum(p.numel() for p in model.parameters())
    assert params > 0
    with torch.no_grad():
        output = model(torch.randn(1, 3, 128, 128))
    assert output["logits"].shape[1] == 300
    assert output["relative_order"].shape == output["successor_order"].shape
