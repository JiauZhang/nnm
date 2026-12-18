import pytest
import torch

from nnm.models.rtdetr.model import RTDetr


def fixed_image(height=480, width=640):
    values = torch.linspace(-1.0, 1.0, 3 * height * width)
    return values.reshape(1, 3, height, width)


def backbone_config(depth):
    return {
        "model_type": "presnet",
        "depth": depth,
        "depth_mult": 1.0,
        "return_idx": [1, 2, 3],
        "freeze_at": -1,
    }


@pytest.mark.pretrained
@pytest.mark.parametrize("depth", [18, 34, 50])
def test_matches_transformers(model_path, depth):
    from pathlib import Path

    from transformers import RTDetrForObjectDetection

    if model_path:
        candidate = Path(model_path) / f"rtdetr_r{depth}vd"
        source = str(candidate if candidate.exists() else model_path)
    else:
        source = f"PekingU/rtdetr_r{depth}vd"
    model = RTDetr.from_pretrained(source, config={"backbone_config": backbone_config(depth)}).eval()
    reference = RTDetrForObjectDetection.from_pretrained(f"PekingU/rtdetr_r{depth}vd").eval()
    image = fixed_image()
    with torch.no_grad():
        output = model(image)
        expected = reference(image)
    logits = (output["logits"][:, -1] - expected.logits).abs()
    boxes = (output["boxes"][:, -1] - expected.pred_boxes).abs()
    print(f"R{depth} LOGITS max={logits.max().item():.3e} BOXES max={boxes.max().item():.3e}")
    torch.testing.assert_close(output["logits"][:, -1], expected.logits, atol=3e-4, rtol=1e-4)
    torch.testing.assert_close(output["boxes"][:, -1], expected.pred_boxes, atol=3e-4, rtol=1e-4)
