from pathlib import Path

import pytest
import torch
from conippets.config import Config

from nnm.models.kitten_tts import KittenTTS

pytestmark = pytest.mark.pretrained


def infer(model, n_token, seed=1234):
    torch.manual_seed(seed)
    ids = torch.randint(0, n_token, (1, 24))
    style = torch.randn(1, 256)
    torch.manual_seed(42)
    return model.infer(ids, style, speed=1.0), ids, style


def repo_variant(model_path):
    config = Config.from_json(str(Path(model_path) / "config.json"))
    return config, config.get("variant")


def test_pretrained_loads(require_model_path, weight_limit):
    weight_limit(require_model_path)
    config, variant = repo_variant(require_model_path)
    model = KittenTTS.from_pretrained(require_model_path, config={"variant": variant}).eval()
    out, _, _ = infer(model, config.n_token)
    assert out["waveform"].numel() > 0
