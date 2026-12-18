import torch

from conippets.config import Config
from nnm.models.vidu.rotary import temporal_rotary, video_rotary
from nnm.models.vidu.editing import EditingPositions, ViduS3EditingMini


def editing_config(**overrides):
    values = dict(
        hidden_size=128,
        num_attention_heads=2,
        num_layers=2,
        ffn_hidden_size=64,
        video_channels=8,
        text_dim=16,
        caption_length=4,
    )
    values.update(overrides)
    return Config(**values)


def positions(head_dim, history_frames=0, sink_chunks=0):
    return EditingPositions(
        video_rotary([(1, 2, 2)], history_frames, head_dim, mode="pow"),
        video_rotary([(history_frames - sink_chunks, 2, 2)], sink_chunks, head_dim, mode="pow"),
        temporal_rotary(1, 1, head_dim, mode="pow"),
        sink_chunks,
    )


def make_ready_model():
    model = ViduS3EditingMini(editing_config()).eval()
    head_dim = 128 // 2
    with torch.no_grad():
        model.prefill_references(
            [torch.randn(4, 8), torch.randn(4, 8)],
            torch.randn(4, 16),
            video_rotary([(1, 2, 2), (1, 2, 2)], 0, head_dim, mode="pow"),
            temporal_rotary(2, 1, head_dim, mode="pow"),
        )
    return model, head_dim


def test_prefill_and_denoise_produce_the_latent_shape():
    model, head_dim = make_ready_model()
    target = torch.randn(4, 8)
    source = torch.randn(4, 8)
    with torch.no_grad():
        out, saved = model.denoise(target, source, [], positions(head_dim), cache_sink=True)
    assert tuple(out.shape) == (4, 8)
    assert torch.isfinite(out).all()
    assert len(saved) == 2 and tuple(saved[0].key.shape) == (4, 2, 64)


def test_history_changes_the_velocity():
    model, head_dim = make_ready_model()
    target = torch.randn(4, 8)
    source = torch.randn(4, 8)
    with torch.no_grad():
        first, current = model.denoise(target, source, [], positions(head_dim), cache_sink=True)
        history = [current]
        second, _ = model.denoise(target, source, history, positions(head_dim, 1, 1), cache_sink=False)
    assert not torch.allclose(first, second)


def test_target_cache_ignores_the_source_but_attention_reads_it():
    model, head_dim = make_ready_model()
    target = torch.randn(4, 8)
    source = torch.randn(4, 8)
    with torch.no_grad():
        out_a, saved_a = model.editing_step(target, source, 1, [], positions(head_dim), cache_sink=True)
        out_b, saved_b = model.editing_step(target, source * 2, 1, [], positions(head_dim), cache_sink=True)
    assert torch.allclose(saved_a[0].key, saved_b[0].key)
    assert torch.allclose(saved_a[0].value, saved_b[0].value)
    assert not torch.allclose(out_a, out_b)
