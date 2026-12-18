import json
import struct
import urllib.request
from pathlib import Path

import pytest
import torch

from conippets.config import Config
from nnm.models.vidu.refiner import RefinerBlock, ViduS3DenseRefiner
from nnm.models.vidu.avatar import TimestepEmbedding
from nnm.models.vidu.rotary import temporal_rotary, video_rotary

REPO = "GensPI/Vidu-S3"
SUBFOLDER = "refiner/avatar/quantized"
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
            "upscaler_channels": 256,
            "upscaler_blocks": 4,
            "dac_channels": 64,
            "rope_interpolate_factor": 8.333333333333334,
            "task": "avatar",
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
            index_path = root / "model.safetensors.index.json"
            self.index = json.loads(index_path.read_text())["weight_map"]
        else:
            raw = read_range(f"{BASE}/model.safetensors.index.json", 0, 10**8)
            self.index = json.loads(raw)["weight_map"]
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
def test_refiner_tensors_match_name_and_shape(reader):
    shapes = reader.shapes()
    with torch.device("meta"):
        model = ViduS3DenseRefiner(repo_config())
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
def test_first_refiner_block_runs_on_real_weights(reader):
    config = repo_config()
    keys = [key for key in reader.index if key.startswith(("vidu_blocks.0.", "timestep_embed."))]
    raw = reader.tensors(keys)

    timestep = TimestepEmbedding(config.hidden_size).to(torch.float32)
    timestep_keys = {key[len("timestep_embed.") :]: value for key, value in raw.items() if key.startswith("timestep_embed.")}
    timestep.load_state_dict(timestep_keys, strict=True)
    block = RefinerBlock(config.hidden_size, config.num_attention_heads, config.ffn_hidden_size, True)
    block_keys = {key[len("vidu_blocks.0.") :]: value for key, value in raw.items() if key.startswith("vidu_blocks.0.")}
    missing, unexpected = block.load_state_dict(block_keys, strict=False)
    assert not missing and not unexpected
    block = block.eval().float()
    with torch.no_grad():
        embeddings = tuple(timestep(torch.tensor([time])) for time in (0.0, 0.5))
    block.precompute_adaln(embeddings)

    head_dim = config.hidden_size // config.num_attention_heads
    frames, height, width, audio_length = 2, 2, 2, 5
    tokens = frames * height * width
    selector = torch.tensor([0] * (height * width) + [1] * ((frames - 1) * height * width))
    video = torch.randn(tokens, config.hidden_size)
    audio = torch.randn(audio_length, config.hidden_size)
    with torch.no_grad():
        out, audio_out = block(
            video,
            audio,
            selector,
            video_rotary(((frames, height, width),), 0, head_dim, mode="exp"),
            temporal_rotary(0, audio_length, head_dim // 4, mode="exp", interpolation=config.rope_interpolate_factor),
        )
    print(f"BLOCK0 out={tuple(out.shape)} std={float(out.std()):.4f} finite={bool(torch.isfinite(out).all())}")
    print(f"AUDIO out={tuple(audio_out.shape)} std={float(audio_out.std()):.4f} finite={bool(torch.isfinite(audio_out).all())}")
    assert tuple(out.shape) == (tokens, config.hidden_size)
    assert tuple(audio_out.shape) == (audio_length, config.hidden_size)
    assert torch.isfinite(out).all() and torch.isfinite(audio_out).all()
