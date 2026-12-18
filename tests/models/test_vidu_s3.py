import math

import torch

from conippets.config import Config
from nnm.models.vidu.avatar import ViduS3AvatarMini
from nnm.models.vidu.rotary import apply_rotary, temporal_rotary, video_rotary


def vidu_config(**overrides):
    values = dict(
        hidden_size=32,
        num_attention_heads=2,
        ffn_hidden_size=64,
        num_layers=2,
        video_channels=16,
        dac_channels=8,
        speech_channels=8,
        text_dim=12,
        caption_length=4,
        reference_embeddings=4,
        chunk_frames=2,
        sink_frame_num=1,
        kv_cache_max_frames=9,
        timesteps=[0.0, 0.75, 1.0],
    )
    values.update(overrides)
    return Config(**values)


def test_rotary_widths_cover_the_head():
    phases = video_rotary([(1, 2, 3)], 0, 32)
    assert phases.widths == (8, 12, 12)
    assert sum(phases.widths) == 32
    assert tuple(phases.cos.shape) == (6, 16)


def test_video_rotary_uses_world_positions():
    phases = video_rotary([(2, 1, 2)], 6, 16)
    assert abs(float(phases.cos[0, 0]) - math.cos(6.0)) < 1e-4
    assert abs(float(phases.cos[2, 0]) - math.cos(7.0)) < 1e-4


def test_apply_rotary_rotates_half_inside_each_axis():
    phases = video_rotary([(1, 1, 1)], 0, 32)
    hidden = torch.randn(1, 2, 32)
    rotated = apply_rotary(hidden, phases)
    offset = 0
    for width in phases.widths:
        half = width // 2
        cos = phases.cos[:, offset // 2 : offset // 2 + half][:, None]
        sin = phases.sin[:, offset // 2 : offset // 2 + half][:, None]
        first = hidden[..., offset : offset + half]
        second = hidden[..., offset + half : offset + width]
        assert torch.allclose(rotated[..., offset : offset + half], first * cos - second * sin, atol=1e-5)
        assert torch.allclose(rotated[..., offset + half : offset + width], second * cos + first * sin, atol=1e-5)
        offset += width


def test_temporal_rotary_broadcasts_one_row():
    phases = temporal_rotary(0, 2, 16, mode="pow")
    assert tuple(phases.cos.shape) == (2, 8)
    assert phases.widths == (16,)
    frequency = 256.0 ** (-2.0 / 16)
    assert abs(float(phases.cos[1, 1]) - math.cos(frequency)) < 1e-5
    assert abs(float(phases.sin[1, 1]) - math.sin(frequency)) < 1e-5


def test_backbone_returns_velocity_and_per_layer_kv():
    model = ViduS3AvatarMini(vidu_config()).eval()
    head_dim = model.hidden // model.heads
    with torch.no_grad():
        outputs, conditions, raw = model.prepare_conditions(
            torch.randn(3, 12),
            torch.randn(4, 16),
            torch.randn(4, 16),
            [],
            temporal_rotary(0, 4, head_dim, mode="exp2"),
            video_rotary([(2, 2, 2)], 0, head_dim),
            video_rotary([(1, 2, 2)], 0, head_dim, mode="pow"),
            torch.zeros(4, dtype=torch.long),
        )
        velocity, kv = model(
            torch.randn(8, 16),
            1,
            conditions,
            [],
            video_rotary([(2, 2, 2)], 0, head_dim),
            video_rotary([(2, 2, 2)], 0, head_dim),
        )
    assert tuple(velocity.shape) == (8, 16)
    assert tuple(kv[0].shape) == (8, 2, 16)
    assert len(outputs) == 2
    assert bool(torch.isfinite(velocity).all())


def test_history_kv_enters_attention():
    model = ViduS3AvatarMini(vidu_config()).eval()
    head_dim = model.hidden // model.heads
    video_rope = video_rotary([(2, 2, 2)], 0, head_dim)
    history_rope = video_rotary([(2, 2, 2)], 0, head_dim)
    with torch.no_grad():
        _, conditions, _ = model.prepare_conditions(
            torch.randn(3, 12),
            torch.randn(4, 16),
            torch.randn(4, 16),
            [],
            temporal_rotary(0, 4, head_dim, mode="exp2"),
            history_rope,
            video_rotary([(1, 2, 2)], 0, head_dim, mode="pow"),
            torch.zeros(4, dtype=torch.long),
        )
        video = torch.randn(8, 16)
        without, kv = model(video, 1, conditions, [], video_rope, history_rope)
        with_history, _ = model(video, 1, conditions, [kv], video_rope, history_rope)
    assert not torch.allclose(without, with_history)
