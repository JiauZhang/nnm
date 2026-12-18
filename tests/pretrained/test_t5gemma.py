import json
import struct
import urllib.request
from pathlib import Path

import pytest
import torch

from conippets.config import Config
from nnm.models.t5gemma import T5GemmaEncoderLayer, T5GemmaEncoderModel

REPO = "google/t5gemma-9b-9b-prefixlm-it"
BASE = f"https://modelscope.cn/models/{REPO}/resolve/master"


def read_file(model_path, name):
    if model_path:
        return (Path(model_path) / name).read_bytes()
    with urllib.request.urlopen(f"{BASE}/{name}", timeout=120) as response:
        return response.read()


def read_range(url, start, end):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


class ShardReader:
    def __init__(self, model_path, index):
        self.root = Path(model_path) if model_path else None
        self.index = index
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
                dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[header[key]["dtype"]]
                output[key] = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(header[key]["shape"])
        return output


def encoder_key(key):
    if key.startswith(("model.decoder.", "lm_head.", "decoder.")):
        return None
    if key.startswith("model."):
        key = key[len("model.") :]
    return key if key.startswith("encoder.") else None


@pytest.fixture(scope="module")
def source(model_path):
    if model_path:
        config = Config.from_json(str(Path(model_path) / "config.json"))
    else:
        raw = json.loads(read_file(None, "config.json"))
        enc = raw["encoder"]
        config = Config(
            vocab_size=enc["vocab_size"],
            hidden_size=enc["hidden_size"],
            num_hidden_layers=enc["num_hidden_layers"],
            num_attention_heads=enc["num_attention_heads"],
            num_key_value_heads=enc["num_key_value_heads"],
            head_dim=enc["head_dim"],
            intermediate_size=enc["intermediate_size"],
            hidden_activation=enc["hidden_activation"],
            rms_norm_eps=enc["rms_norm_eps"],
            attention_bias=enc["attention_bias"],
            attn_logit_softcapping=enc["attn_logit_softcapping"],
            query_pre_attn_scalar=enc["query_pre_attn_scalar"],
            rope_theta=enc["rope_theta"],
            layer_types=enc["layer_types"],
            sliding_window=enc["sliding_window"],
            max_position_embeddings=enc["max_position_embeddings"],
            pad_token_id=raw.get("pad_token_id", 0),
        )
    index = json.loads(read_file(model_path, "model.safetensors.index.json"))["weight_map"]
    return config, ShardReader(model_path, index)


@pytest.mark.pretrained
def test_encoder_tensors_match_name_and_shape(source):
    config, reader = source
    shapes = reader.shapes()
    real = {encoder_key(key): shape for key, shape in shapes.items() if encoder_key(key)}
    with torch.device("meta"):
        model = T5GemmaEncoderModel(config)
    ours = {key: list(value.shape) for key, value in model.state_dict().items()}
    missing = sorted(set(real) - set(ours))
    extra = sorted(set(ours) - set(real))
    wrong = [(key, ours[key], real[key]) for key in ours if key in real and ours[key] != real[key]]
    print(f"TENSORS checkpoint={len(real)} model={len(ours)} missing={len(missing)} extra={len(extra)} wrong={len(wrong)}")
    for name in missing[:8]:
        print("MISSING", name)
    for name in extra[:8]:
        print("EXTRA", name)
    for item in wrong[:6]:
        print("SHAPE", item)
    assert not missing and not extra and not wrong


@pytest.mark.pretrained
def test_first_encoder_layer_matches_transformers_on_real_weights(source):
    from transformers import T5GemmaConfig, T5GemmaModuleConfig
    from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderLayer as ReferenceLayer

    config, reader = source
    prefix = "model.encoder.layers.0."
    keys = [key for key in reader.index if key.startswith(prefix)]
    raw = reader.tensors(keys)
    state = {key[len(prefix) :]: value.float() for key, value in raw.items()}
    layer = T5GemmaEncoderLayer(config, 0).eval().float()
    missing, unexpected = layer.load_state_dict(state, strict=False)
    print(f"LAYER0 tensors={len(state)} missing={len(missing)} unexpected={len(unexpected)}")
    assert not missing and not unexpected

    fields = dict(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        attention_bias=config.attention_bias,
        rms_norm_eps=config.rms_norm_eps,
        attn_logit_softcapping=config.attn_logit_softcapping,
        query_pre_attn_scalar=config.query_pre_attn_scalar,
        rope_theta=config.rope_theta,
        max_position_embeddings=config.max_position_embeddings,
        sliding_window=config.sliding_window,
        layer_types=config.layer_types,
        hidden_activation=config.hidden_activation,
        pad_token_id=config.pad_token_id,
    )
    reference_config = T5GemmaConfig(encoder=T5GemmaModuleConfig(**fields).to_dict(), is_encoder_decoder=False)
    reference = ReferenceLayer(reference_config.encoder, 0).eval().float()
    reference.load_state_dict(state, strict=True)

    length = 16
    hidden = torch.randn(1, length, config.hidden_size)
    inv = 1.0 / (config.rope_theta ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim))
    angles = torch.arange(length, dtype=torch.float32)[:, None] * inv[None]
    angles = torch.cat([angles, angles], dim=-1)
    cos, sin = angles.cos()[None], angles.sin()[None]
    with torch.no_grad():
        ours = layer(hidden, cos[:, None], sin[:, None], None, None)
        theirs = reference(hidden, (cos, sin))
    theirs = theirs[0] if isinstance(theirs, (tuple, list)) else theirs
    delta = float((ours - theirs).abs().max())
    print(f"LAYER0 delta={delta:.3e} std={float(ours.std()):.4f} finite={bool(torch.isfinite(ours).all())}")
    assert torch.isfinite(ours).all()
    assert torch.allclose(ours, theirs, atol=1e-3, rtol=1e-3)
