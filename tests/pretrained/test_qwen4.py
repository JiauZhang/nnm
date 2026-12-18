import json
import re
from pathlib import Path

import pytest
import torch

from conippets.config import Config
from nnm.models.qwen4 import Qwen4DecoderLayer, Qwen4Rotary
from nnm.models.qwen4.vl import Qwen4VLM
from nnm.pretrained import FP8_DTYPES, dequant_block_fp8

REPO = "Qwen/Qwen4-35B-A3B-FP8"
SCALE_SUFFIX = "weight_scale_inv"
SCALE_DTYPES = ("weight_scale_inv", "weight_scale_2")


def rename(key):
    key = re.sub(r"\.ngram_embedding\.shard_(\d+)\.weight$", r".ngram_embedding.shards.\1.weight", key)
    if key.startswith("model.language_model."):
        key = "lm.model." + key[len("model.language_model.") :]
    elif key.startswith("model.visual."):
        key = "visual." + key[len("model.visual.") :]
    elif key.startswith("lm_head."):
        key = "lm.lm_head." + key[len("lm_head.") :]
    return key


def read_header(url):
    import struct
    import urllib.request

    def fetch(start, end):
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()

    size = struct.unpack("<Q", fetch(0, 7))[0]
    return {key: value for key, value in json.loads(fetch(8, 8 + size - 1)).items() if key != "__metadata__"}


def repo_file(model_path, name):
    if model_path:
        return str(Path(model_path) / name)
    huggingface_hub = pytest.importorskip("huggingface_hub")
    return huggingface_hub.hf_hub_download(REPO, name)


@pytest.fixture(scope="module")
def checkpoint(model_path):
    config = Config.from_json(repo_file(model_path, "config.json"))
    index = json.loads(Path(repo_file(model_path, "model.safetensors.index.json")).read_text())
    return config, index["weight_map"]


@pytest.mark.pretrained
def test_fp8_block_dequant_multiplies_uniform_tiles():
    weight = torch.full((256, 128), 2.0, dtype=torch.float8_e4m3fn)
    result = dequant_block_fp8(weight, torch.tensor([[0.5], [4.0]]))
    assert torch.allclose(result[:128], torch.full((128, 128), 1.0))
    assert torch.allclose(result[128:], torch.full((128, 128), 8.0))


@pytest.mark.pretrained
def test_every_checkpoint_tensor_matches_name_and_shape(checkpoint):
    from huggingface_hub import hf_hub_url

    config, weight_map = checkpoint
    tensors = {}
    for shard in sorted(set(weight_map.values())):
        tensors.update(read_header(hf_hub_url(REPO, shard)))
    tensors = {
        rename(key): value
        for key, value in tensors.items()
        if not key.endswith(SCALE_DTYPES) and not (key.endswith("weight_scale") and "ngram_embedding" not in key)
    }
    with torch.device("meta"):
        model = Qwen4VLM(config)
    state = model.state_dict()
    missing = sorted(set(tensors) - set(state))
    extra = sorted(set(state) - set(tensors))
    wrong = [
        (key, list(state[key].shape), tensors[key]["shape"])
        for key in state
        if key in tensors and list(state[key].shape) != tensors[key]["shape"]
    ]
    print(f"TENSORS checkpoint={len(tensors)} model={len(state)} missing={len(missing)} extra={len(extra)} wrong={len(wrong)}")
    for name in missing[:8]:
        print("MISSING", name)
    for name in extra[:8]:
        print("EXTRA", name)
    for item in wrong[:6]:
        print("SHAPE", item)
    assert not missing and not extra and not wrong


def load_layer(weight_map, model_path, index):
    from safetensors.torch import safe_open

    prefix = f"model.language_model.layers.{index}."
    shards = sorted({path for key, path in weight_map.items() if key.startswith(prefix)})
    raw = {}
    for shard in shards:
        with safe_open(repo_file(model_path, shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith(prefix):
                    raw[key] = handle.get_tensor(key)
    scales = {key: value for key, value in raw.items() if key.endswith(SCALE_SUFFIX)}
    layer_state = {}
    for key, value in raw.items():
        if key.endswith(SCALE_SUFFIX):
            continue
        if value.dtype in FP8_DTYPES:
            value = dequant_block_fp8(value, scales[key[: -len("weight")] + SCALE_SUFFIX])
        layer_state[key[len(prefix) :]] = value
    return len(shards), layer_state


@pytest.mark.pretrained
def test_first_layer_runs_on_real_weights_and_ignores_the_chunk_size(checkpoint, model_path):
    config, weight_map = checkpoint
    text_config = config.text_config if isinstance(config.text_config, Config) else Config(**config.text_config)
    shards, layer_state = load_layer(weight_map, model_path, 0)

    layer = Qwen4DecoderLayer(text_config, 0, text_config.layer_types[0]).eval().float()
    missing, unexpected = layer.load_state_dict(layer_state, strict=False)
    print(f"SHARDS {shards} tensors={len(layer_state)} missing={len(missing)} unexpected={len(unexpected)}")
    assert not missing and not unexpected
    hidden = torch.randn(1, 32, text_config.hidden_size * text_config.hc_count)
    cos, sin = Qwen4Rotary(text_config)(torch.arange(32)[None])
    empty_ids = torch.zeros(1, 32, dtype=torch.long)
    with torch.no_grad():
        wide = layer(hidden, cos, sin, empty_ids)
        layer.linear_attn.chunk_size = 7
        narrow = layer(hidden, cos, sin, empty_ids)
    assert torch.isfinite(wide).all()
    delta = float((wide - narrow).abs().max())
    print(f"CHUNK max={delta:.3e} hidden_std={float(wide.std()):.4f}")
    torch.testing.assert_close(wide, narrow, atol=2e-3, rtol=2e-3)


@pytest.mark.pretrained
def test_sparse_attention_layer_runs_on_real_weights(checkpoint, model_path):
    config, weight_map = checkpoint
    text_config = config.text_config if isinstance(config.text_config, Config) else Config(**config.text_config)
    index = text_config.layer_types.index("full_attention")
    shards, layer_state = load_layer(weight_map, model_path, index)
    layer = Qwen4DecoderLayer(text_config, index, text_config.layer_types[index]).eval().float()
    missing, unexpected = layer.load_state_dict(layer_state, strict=False)
    print(f"SHARDS {shards} tensors={len(layer_state)} missing={len(missing)} unexpected={len(unexpected)}")
    assert not missing and not unexpected
    hidden = torch.randn(1, 24, text_config.hidden_size * text_config.hc_count)
    cos, sin = Qwen4Rotary(text_config)(torch.arange(24)[None])
    ids = torch.zeros(1, 24, dtype=torch.long)
    with torch.no_grad():
        output = layer(hidden, cos, sin, ids)
    print(f"QSA out={tuple(output.shape)} std={float(output.std()):.4f} finite={bool(torch.isfinite(output).all())}")
    assert torch.isfinite(output).all()
    assert tuple(output.shape) == (1, 24, text_config.hidden_size * text_config.hc_count)
