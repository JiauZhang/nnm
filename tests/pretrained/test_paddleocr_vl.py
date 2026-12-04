import pytest
import torch

from nnm.models.paddle_ocr.vl.model import PaddleOCRVL

pytestmark = pytest.mark.pretrained


def test_from_pretrained(local_weights_root):
    model = PaddleOCRVL.from_pretrained(str(local_weights_root / "paddleocr-vl-1.8"), weights={"device": "cpu"}).eval()
    params = sum(p.numel() for p in model.parameters())
    assert params > 0
    grid = torch.tensor([[1, 8, 8]])
    input_ids = torch.randint(6, model.language_model.embed_tokens.num_embeddings, (1, 24))
    input_ids[0, 4:20] = model.image_token_id
    pixel_values = torch.randn(64, 3, 14, 14)
    mm = torch.zeros(1, 24, dtype=torch.long)
    mm[0, 4:20] = 1
    with torch.no_grad():
        output = model(input_ids, pixel_values, grid, mm)
    assert output.shape == (1, 24, model.lm_head.out_features)
