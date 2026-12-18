import json

import pytest
import torch

from conippets.config import Config
from nnm.models.vidu.avatar import DenseBlock, TimestepEmbedding, ViduS3AvatarMini
from nnm.models.vidu.rotary import temporal_rotary, video_rotary

REPO = "GensPI/Vidu-S3"
SUBFOLDER = "avatar-mini/backbone/bf16"
SHARDS = [f"{SUBFOLDER}/model-{index:05d}-of-00005.safetensors" for index in range(1, 6)]


def repo_config():
    return Config(
        **{
            "hidden_size": 4096,
            "video_channels": 48,
            "num_attention_heads": 32,
            "num_layers": 24,
            "ffn_hidden_size": 10880,
            "text_dim": 3584,
            "caption_length": 4096,
            "dac_channels": 64,
            "speech_channels": 768,
            "reference_embeddings": 8,
            "rope_interpolate_factor": 8.333333333333334,
            "chunk_frames": 3,
            "sink_frame_num": 4,
            "kv_cache_max_frames": 19,
            "timesteps": [0.0, 0.75, 0.953125, 1.0],
        }
    )


def read_header(url):
    import struct
    import urllib.request

    request = urllib.request.Request(url, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(request, timeout=120) as response:
        size = struct.unpack("<Q", response.read(8))[0]
    request = urllib.request.Request(url, headers={"Range": f"bytes=8-{7 + size}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return {key: value for key, value in json.loads(response.read()).items() if key != "__metadata__"}


@pytest.fixture(scope="module")
def checkpoint_index():
    from huggingface_hub import hf_hub_url

    tables = {}
    for shard in SHARDS:
        tables.update(read_header(hf_hub_url(REPO, shard)))
    return tables


@pytest.mark.pretrained
def test_every_checkpoint_tensor_matches_name_and_shape(checkpoint_index):
    with torch.device("meta"):
        model = ViduS3AvatarMini(repo_config())
    state = model.state_dict()
    missing = sorted(set(checkpoint_index) - set(state))
    extra = sorted(set(state) - set(checkpoint_index))
    wrong = [
        (key, list(state[key].shape), checkpoint_index[key]["shape"])
        for key in state
        if key in checkpoint_index and list(state[key].shape) != checkpoint_index[key]["shape"]
    ]
    print(
        f"TENSORS checkpoint={len(checkpoint_index)} model={len(state)} missing={len(missing)} extra={len(extra)} wrong={len(wrong)}"
    )
    for name in missing[:8]:
        print("MISSING", name)
    for name in extra[:8]:
        print("EXTRA", name)
    for item in wrong[:4]:
        print("SHAPE", item)
    assert not missing and not extra and not wrong


@pytest.mark.pretrained
def test_first_block_runs_on_real_weights():
    from huggingface_hub import hf_hub_download
    from safetensors.torch import safe_open

    config = repo_config()
    path = hf_hub_download(REPO, SHARDS[0])
    wanted = ("vidu_blocks.0.", "timestep_embed.")
    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.startswith(wanted):
                tensors[key] = handle.get_tensor(key)
    block = DenseBlock(
        config.hidden_size, config.num_attention_heads, config.ffn_hidden_size, True, False, config.reference_embeddings
    ).to(torch.float32)
    block_state = {
        key[len("vidu_blocks.0.") :]: value.float() for key, value in tensors.items() if key.startswith("vidu_blocks.0.")
    }
    missing, unexpected = block.load_state_dict(block_state, strict=False)
    assert not missing and not unexpected
    timestep = TimestepEmbedding(config.hidden_size).to(torch.float32)
    timestep.load_state_dict(
        {key[len("timestep_embed.") :]: value.float() for key, value in tensors.items() if key.startswith("timestep_embed.")}
    )
    with torch.no_grad():
        embeddings = tuple(timestep(torch.tensor([time])) for time in config.timesteps)
    block.precompute_adaln(embeddings)

    head_dim = config.hidden_size // config.num_attention_heads
    caption = torch.randn(5, config.hidden_size)
    audio = torch.randn(6, config.hidden_size)
    reference = torch.randn(4, config.hidden_size)
    with torch.no_grad():
        captions, audios, references, conditions = block.self_attention.prepare_conditions(
            caption,
            audio,
            reference,
            [],
            temporal_rotary(0, 6, head_dim, mode="exp2"),
            video_rotary([(1, 2, 2)], 0, head_dim),
            video_rotary([(1, 2, 2)], 0, head_dim, mode="pow"),
            torch.zeros(4, dtype=torch.long),
        )
        velocity, kv = block(
            torch.randn(8, config.hidden_size),
            1,
            conditions,
            [],
            video_rotary([(2, 2, 2)], 0, head_dim),
            video_rotary([(2, 2, 2)], 0, head_dim),
        )
    print(f"BLOCK0 out={tuple(velocity.shape)} std={float(velocity.std()):.4f} finite={bool(torch.isfinite(velocity).all())}")
    print(
        f"COND caption={tuple(captions.shape)} audio={tuple(audios.shape)} reference={tuple(references.shape)} kv={tuple(kv[0].shape)}"
    )
    assert bool(torch.isfinite(velocity).all())
    assert tuple(velocity.shape) == (8, config.hidden_size)
