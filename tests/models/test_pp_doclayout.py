import torch

from nnm.models.paddle_ocr.layout.model import PPDocLayoutV4
from tests.models.paddle_ocr_configs import doclayout_config


def test_forward():
    model = PPDocLayoutV4(doclayout_config()).eval()
    with torch.no_grad():
        output = model(torch.randn(1, 3, 64, 64))
    assert tuple(output["logits"].shape) == (1, 4, 3)
    assert tuple(output["warp_params"].shape) == (1, 5)
    assert output["relative_order"].shape == output["successor_order"].shape == (1, 4, 4)
    assert output["hidden"].shape[1] == 2


def test_denoising_embedding_is_checkpoint_only():
    config = doclayout_config()
    assert PPDocLayoutV4(config).denoising_class_embed is None
    config = dict(config)
    config["num_denoising"] = 4
    from conippets.config import Config

    model = PPDocLayoutV4(Config(**config))
    assert model.denoising_class_embed.num_embeddings == 3
