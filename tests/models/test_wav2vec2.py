import torch

from conippets.config import Config
from nnm.models.wav2vec2 import Wav2Vec2


def config(**overrides):
    values = dict(
        conv_dim=[512, 512, 512, 512, 512, 512, 512],
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_bias=False,
        hidden_size=768,
        num_attention_heads=12,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_conv_pos_embeddings=128,
        num_conv_pos_embedding_groups=16,
        layer_norm_eps=1e-5,
    )
    values.update(overrides)
    return Config(**values)


def test_one_second_of_audio_gives_fifty_frames():
    model = Wav2Vec2(config(num_hidden_layers=1)).eval()
    with torch.no_grad():
        hidden = model(torch.randn(1, 16000))
    assert tuple(hidden.shape) == (1, 49, 768)


def test_batch_and_two_seconds():
    model = Wav2Vec2(config(num_hidden_layers=1)).eval()
    with torch.no_grad():
        hidden = model(torch.randn(2, 32000))
    assert tuple(hidden.shape) == (2, 99, 768)
