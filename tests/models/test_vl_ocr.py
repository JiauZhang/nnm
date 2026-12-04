import torch
from conippets.config import Config

from nnm.models.paddle_ocr.vl.model import PaddleOCRVL

TEXT_TINY = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "rope_parameters": {"mrope_section": [4, 2, 2], "rope_type": "default"},
    "vocab_size": 200,
    "max_position_embeddings": 512,
    "pad_token_id": 0,
}

VISION_TINY = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_channels": 3,
    "image_size": 56,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "hidden_act": "gelu_pytorch_tanh",
    "layer_norm_eps": 1e-6,
}


def vl_config():
    return Config(text_config=Config(**TEXT_TINY), vision_config=Config(**VISION_TINY), image_token_id=5)


def test_forward_multimodal():
    model = PaddleOCRVL(vl_config()).eval()
    input_ids = torch.randint(6, 200, (1, 10))
    input_ids[0, 2:6] = 5
    pixel_values = torch.randn(16, 3, 14, 14)
    image_grid_thw = torch.tensor([[1, 4, 4]])
    mm_token_type_ids = torch.zeros(1, 10, dtype=torch.long)
    mm_token_type_ids[0, 2:6] = 1
    with torch.no_grad():
        output = model(input_ids, pixel_values, image_grid_thw, mm_token_type_ids)
    assert tuple(output.shape) == (1, 10, 200)


def test_forward_text_only():
    model = PaddleOCRVL(vl_config()).eval()
    input_ids = torch.randint(6, 200, (2, 8))
    with torch.no_grad():
        output = model(input_ids)
    assert tuple(output.shape) == (2, 8, 200)


def test_vision_tower_packs_pages():
    model = PaddleOCRVL(vl_config()).eval()
    pixel_values = torch.randn(16, 3, 14, 14)
    with torch.no_grad():
        features = model.get_image_features(pixel_values, torch.tensor([[1, 4, 4]]))
    assert tuple(features.shape) == (4, 64)
