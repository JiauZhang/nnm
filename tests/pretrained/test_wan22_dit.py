import json
import struct
import urllib.request

import pytest
import torch

from conippets.config import Config
from nnm.models.wan22.dit import Wan22Model, WanAttentionBlock, rope_params

REPO = "Wan-AI/Wan2.2-TI2V-5B"
BASE = f"https://modelscope.cn/models/{REPO}/resolve/master"
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}


def repo_config():
    return Config(
        **{
            "dim": 3072,
            "eps": 1e-06,
            "ffn_dim": 14336,
            "freq_dim": 256,
            "in_dim": 48,
            "model_type": "ti2v",
            "num_heads": 24,
            "num_layers": 30,
            "out_dim": 48,
            "text_len": 512,
            "text_dim": 4096,
            "patch_size": [1, 2, 2],
            "qk_norm": True,
            "cross_attn_norm": True,
        }
    )


def read_range(url, start, end):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


class ShardReader:
    def __init__(self):
        raw = read_range(f"{BASE}/diffusion_pytorch_model.safetensors.index.json", 0, 10**8)
        self.index = json.loads(raw)["weight_map"]
        self.headers = {}

    def header(self, shard):
        if shard not in self.headers:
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
            url = f"{BASE}/{shard}"
            header = self.header(shard)
            base = 8 + struct.unpack("<Q", read_range(url, 0, 7))[0]
            for key in shard_keys:
                start, end = header[key]["data_offsets"]
                raw = read_range(url, base + start, base + end - 1)
                tensor = torch.frombuffer(bytearray(raw), dtype=DTYPES[header[key]["dtype"]])
                output[key] = tensor.reshape(header[key]["shape"]).clone()
        return output


@pytest.fixture(scope="module")
def reader():
    return ShardReader()


@pytest.mark.pretrained
def test_dit_tensors_match_name_and_shape(reader):
    shapes = reader.shapes()
    with torch.device("meta"):
        model = Wan22Model(repo_config())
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
def test_first_dit_block_runs_on_real_weights(reader):
    config = repo_config()
    keys = [key for key in reader.index if key.startswith("blocks.0.")]
    raw = reader.tensors(keys)
    block = WanAttentionBlock(
        config.dim,
        config.ffn_dim,
        config.num_heads,
        qk_norm=config.get("qk_norm", True),
        cross_attn_norm=config.get("cross_attn_norm", True),
        eps=config.eps,
    )
    state = {key[len("blocks.0.") :]: value for key, value in raw.items()}
    missing, unexpected = block.load_state_dict(state, strict=False)
    assert not missing and not unexpected
    block = block.eval().float()

    head_dim = config.dim // config.num_heads
    freqs = torch.cat(
        [
            rope_params(1024, head_dim - 4 * (head_dim // 6)),
            rope_params(1024, 2 * (head_dim // 6)),
            rope_params(1024, 2 * (head_dim // 6)),
        ],
        dim=1,
    )
    grid_sizes = torch.tensor([[2, 2, 2]])
    tokens = 8
    hidden = torch.randn(1, tokens, config.dim)
    modulation = torch.randn(1, tokens, 6, config.dim)
    context = torch.randn(1, 6, config.dim)
    with torch.no_grad():
        out = block(hidden, modulation, grid_sizes, freqs, context)
    print(f"BLOCK0 out={tuple(out.shape)} std={float(out.std()):.4f} finite={bool(torch.isfinite(out).all())}")
    assert tuple(out.shape) == (1, tokens, config.dim)
    assert torch.isfinite(out).all()
