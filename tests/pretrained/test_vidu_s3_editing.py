import json
import struct
import urllib.request
from pathlib import Path

import pytest
import torch

from conippets.config import Config
from nnm.models.vidu.avatar import TimestepEmbedding
from nnm.models.vidu.rotary import temporal_rotary, video_rotary
from nnm.models.vidu.editing import EditingBlock, EditingPositions, ViduS3EditingMini

REPO = "GensPI/Vidu-S3"
SUBFOLDER = "editing-mini/backbone/bf16"
BASE = f"https://modelscope.cn/models/{REPO}/resolve/master/{SUBFOLDER}"
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I8": torch.int8}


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
            "timesteps": [0.0, 0.75, 1.0],
            "sink_frame_num": 1,
            "kv_cache_max_frames": 7,
            "chunk_frames": 1,
        }
    )


def read_range(url, start, end):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


class ShardReader:
    def __init__(self, model_path):
        root = Path(model_path) if model_path else None
        if root:
            self.index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        else:
            self.index = json.loads(read_range(f"{BASE}/model.safetensors.index.json", 0, 10**8))["weight_map"]
        self.root = root
        self.headers = {}

    def header(self, shard):
        if shard not in self.headers:
            if self.root:
                raw = (self.root / shard).read_bytes()
                size = struct.unpack("<Q", raw[:8])[0]
                self.headers[shard] = json.loads(raw[8 : 8 + size])
            else:
                url = f"{BASE}/{shard}"
                size = struct.unpack("<Q", read_range(url, 0, 7))[0]
                self.headers[shard] = json.loads(read_range(url, 8, 8 + size - 1))
        return self.headers[shard]

    def shapes(self):
        shapes = {}
        for shard in sorted(set(self.index.values())):
            for key, info in self.header(shard).items():
                if key != "__metadata__":
                    shapes[key] = info["shape"]
        return shapes

    def tensors(self, keys):
        grouped = {}
        for key in keys:
            grouped.setdefault(self.index[key], []).append(key)
        output = {}
        for shard, shard_keys in grouped.items():
            header = self.header(shard)
            if self.root:
                from safetensors.torch import safe_open

                with safe_open(str(self.root / shard), framework="pt", device="cpu") as handle:
                    for key in shard_keys:
                        output[key] = handle.get_tensor(key)
                continue
            url = f"{BASE}/{shard}"
            header_size = struct.unpack("<Q", read_range(url, 0, 7))[0]
            for key in shard_keys:
                start, end = header[key]["data_offsets"]
                raw = read_range(url, 8 + header_size + start, 8 + header_size + end - 1)
                tensor = torch.frombuffer(bytearray(raw), dtype=DTYPES[header[key]["dtype"]])
                output[key] = tensor.reshape(header[key]["shape"])
        return output


@pytest.fixture(scope="module")
def reader(model_path):
    return ShardReader(model_path)


@pytest.mark.pretrained
def test_editing_tensors_match_name_and_shape(reader):
    shapes = reader.shapes()
    with torch.device("meta"):
        model = ViduS3EditingMini(repo_config())
    ours = {key: list(value.shape) for key, value in model.state_dict().items()}
    missing = sorted(set(shapes) - set(ours))
    extra = sorted(set(ours) - set(shapes))
    wrong = [(key, ours[key], shapes[key]) for key in ours if key in shapes and ours[key] != shapes[key]]
    print(f"TENSORS checkpoint={len(shapes)} model={len(ours)} missing={len(missing)} extra={len(extra)} wrong={len(wrong)}")
    for name in missing[:8]:
        print("MISSING", name)
    for name in extra[:8]:
        print("EXTRA", name)
    for item in wrong[:6]:
        print("SHAPE", item)
    assert not missing and not extra and not wrong


@pytest.mark.pretrained
def test_first_editing_block_runs_on_real_weights(reader):
    config = repo_config()
    keys = [key for key in reader.index if key.startswith(("vidu_blocks.0.", "timestep_embed."))]
    raw = reader.tensors(keys)
    timestep = TimestepEmbedding(config.hidden_size)
    timestep.load_state_dict(
        {key[len("timestep_embed.") :]: value for key, value in raw.items() if key.startswith("timestep_embed.")},
        strict=True,
    )
    block = EditingBlock(config.hidden_size, config.num_attention_heads, config.ffn_hidden_size, False)
    missing, unexpected = block.load_state_dict(
        {key[len("vidu_blocks.0.") :]: value for key, value in raw.items() if key.startswith("vidu_blocks.0.")},
        strict=False,
    )
    assert not missing and not unexpected
    block = block.eval().float()
    with torch.no_grad():
        embeddings = tuple(timestep(torch.tensor([time])) for time in config.timesteps)
    block.precompute_adaln(embeddings)

    head_dim = config.hidden_size // config.num_attention_heads
    tokens, reference_tokens, caption_tokens = 4, 4, 5
    video_rope = video_rotary([(1, 2, 2)], 0, head_dim, mode="pow")
    window_rope = video_rotary([(0, 2, 2)], 0, head_dim, mode="pow")
    segment = temporal_rotary(1, 1, head_dim, mode="pow")
    positions = EditingPositions(video_rope, window_rope, segment, 0)
    reference = torch.randn(reference_tokens, config.hidden_size)
    caption = torch.randn(caption_tokens, config.hidden_size)
    target = torch.randn(tokens, config.hidden_size)
    source = torch.randn(tokens, config.hidden_size)
    with torch.no_grad():
        _, _, prefill_conditions = block.prefill_editing(
            reference,
            caption,
            video_rotary([(1, 2, 2)], 0, head_dim, mode="pow"),
            temporal_rotary(2, 1, head_dim, mode="pow"),
        )
        target_out, source_out, video_kv = block.forward_editing(target, source, 1, prefill_conditions, [], positions, True)
    print(
        f"BLOCK0 prefill_ref={tuple(prefill_conditions.reference.key.shape)} target={tuple(target_out.shape)} std={float(target_out.std()):.4f}"
    )
    print(
        f"SOURCE out={tuple(source_out.shape)} kv={tuple(video_kv.key.shape)} finite={bool(torch.isfinite(target_out).all())}"
    )
    assert tuple(target_out.shape) == (tokens, config.hidden_size)
    assert tuple(source_out.shape) == (tokens, config.hidden_size)
    assert torch.isfinite(target_out).all() and torch.isfinite(source_out).all()
