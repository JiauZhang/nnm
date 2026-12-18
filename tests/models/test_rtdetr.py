import torch

from conippets.config import Config
from nnm.models.rtdetr.model import RTDetr


def rtdetr_config(**overrides):
    values = dict(
        backbone_config={
            "model_type": "presnet",
            "depth": 18,
            "depth_mult": 0.25,
            "return_idx": [1, 2, 3],
            "freeze_at": -1,
        },
        hidden_size=64,
        positional_encoding_temperature=10000,
        layer_norm_eps=1e-5,
        dropout=0.0,
        normalize_before=False,
        num_labels=3,
        num_queries=20,
        num_denoising=0,
        label_noise_ratio=0.0,
        box_noise_scale=0.0,
        num_feature_levels=3,
        encoder_hidden_dim=64,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=128,
        encoder_activation_function="relu",
        encode_proj_layers=[2],
        hidden_expansion=0.5,
        activation_function="relu",
        decoder_layers=2,
        decoder_attention_heads=2,
        decoder_ffn_dim=128,
        decoder_activation_function="relu",
        decoder_n_points=4,
    )
    values.update(overrides)
    return Config(**values)


def test_forward_shapes():
    model = RTDetr(rtdetr_config()).eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 64, 64))
    assert tuple(output["logits"].shape) == (2, 2, 20, 3)
    assert tuple(output["boxes"].shape) == (2, 2, 20, 4)
    assert tuple(output["enc_topk_logits"].shape) == (2, 20, 3)
    assert tuple(output["enc_topk_boxes"].shape) == (2, 20, 4)
    assert output["boxes"].min() >= 0.0 and output["boxes"].max() <= 1.0


def test_denoising_queries_extend_query_axis():
    config = rtdetr_config(num_denoising=8, label_noise_ratio=0.5, box_noise_scale=1.0)
    model = RTDetr(config).train()
    targets = [
        {"labels": torch.tensor([0]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])},
        {"labels": torch.tensor([1, 2]), "boxes": torch.tensor([[0.3, 0.3, 0.1, 0.1], [0.7, 0.6, 0.2, 0.2]])},
    ]
    output = model(torch.randn(2, 3, 64, 64), targets=targets)
    assert output["denoising"]["num_denoising"] == 16
    assert tuple(output["logits"].shape) == (2, 2, 36, 3)
    assert len(output["denoising"]["positive_index"]) == 2
