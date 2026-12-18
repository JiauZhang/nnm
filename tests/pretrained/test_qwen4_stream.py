import gc
import json
from pathlib import Path
from unittest import mock

import pytest
import torch
from torch import nn

from conippets.config import Config
from nnm.models.qwen4 import language as qwen4
from nnm.models.qwen4 import Qwen4DecoderLayer, Qwen4GatedResidual, Qwen4Rotary
from nnm.pretrained import FP8_DTYPES, dequant_block_fp8

REPO = "Qwen/Qwen4-35B-A3B-FP8"


class LazyNgramTable(nn.Module):
    def __init__(self, rows, head_dim, parts):
        super().__init__()
        self.rows = rows
        self.head_dim = head_dim
        self.parts = parts
        self.register_buffer("weight_scale", torch.ones(1))


def load_state(weight_map, root, prefix, skip=()):
    from safetensors.torch import safe_open

    shards = sorted({path for key, path in weight_map.items() if key.startswith(prefix)})
    raw = {}
    for shard in shards:
        with safe_open(str(root / shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith(prefix) and not any(token in key for token in skip):
                    raw[key] = handle.get_tensor(key)
    scales = {key: value for key, value in raw.items() if key.endswith("weight_scale_inv")}
    state = {}
    for key, value in raw.items():
        if key.endswith("weight_scale_inv"):
            continue
        if value.dtype in FP8_DTYPES:
            value = dequant_block_fp8(value, scales[key[: -len("weight")] + "weight_scale_inv"])
        state[key[len(prefix) :]] = value
    return state


def lazy_lookup_factory(weight_map, root, index):
    def lookup(self, rows):
        from safetensors.torch import safe_open

        flat = rows.reshape(-1)
        part = torch.div(flat, self.shard_rows, rounding_mode="floor")
        local = flat - part * self.shard_rows
        output = torch.zeros(flat.shape[0], self.head_dim)
        scale = self.ngram_embedding.weight_scale.float()
        handles = {}
        order = torch.argsort(part)
        ordered = part[order]
        try:
            for shard_index in ordered.unique().tolist():
                chosen = order[ordered == shard_index]
                key = f"model.language_model.layers.{index}.ple.ple_embedding.ngram_embedding.shard_{shard_index}.weight"
                if shard_index not in handles:
                    handles[shard_index] = safe_open(str(root / weight_map[key]), framework="pt", device="cpu")
                values = handles[shard_index].get_slice(key)[local[chosen]].to(torch.float32)
                output[chosen] = values * scale
        finally:
            for handle in handles.values():
                handle.__exit__(None, None, None)
        return output.view(*rows.shape, self.head_dim)

    return lookup


@pytest.mark.pretrained
def test_all_layers_run_layer_by_layer_on_real_weights(model_path):
    root = Path(model_path)
    config = Config.from_json(str(root / "config.json"))
    text_config = config.text_config if isinstance(config.text_config, Config) else Config(**config.text_config)
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    hidden = load_state(weight_map, root, "model.language_model.embed_tokens.")["weight"].float()
    embedding = nn.Embedding.from_pretrained(hidden)
    input_ids = torch.tensor([[1, 248044, 13, 892, 42, 7, 310, 1928]])
    length = input_ids.shape[1]
    cos, sin = Qwen4Rotary(text_config)(torch.arange(length)[None])
    with torch.no_grad():
        stream = embedding(input_ids).repeat(1, 1, text_config.hc_count)
        for index, layer_type in enumerate(text_config.layer_types):
            prefix = f"model.language_model.layers.{index}."
            if index == 1:
                state = load_state(weight_map, root, prefix, skip=("ngram_embedding.shard_",))
                with mock.patch.object(qwen4, "Qwen4NgramTable", LazyNgramTable):
                    with torch.device("meta"):
                        layer = Qwen4DecoderLayer(text_config, index, layer_type)
                    layer = layer.to_empty(device="cpu")
            else:
                state = load_state(weight_map, root, prefix)
                with torch.device("meta"):
                    layer = Qwen4DecoderLayer(text_config, index, layer_type)
                layer = layer.to_empty(device="cpu")
            missing, unexpected = layer.load_state_dict(state, strict=False)
            if index == 1:
                layer.ple.ple_embedding._lookup = lazy_lookup_factory(weight_map, root, index).__get__(layer.ple.ple_embedding)
                assert not unexpected
                assert all(key.startswith("ple.ple_embedding.ngram_embedding") for key in missing), missing
            else:
                assert not missing and not unexpected, (missing, unexpected)
            layer = layer.eval()
            stream = layer(stream, cos, sin, input_ids)
            print(
                f"LAYER {index:2d} {layer_type:16s} std={float(stream.std()):.4f} finite={bool(torch.isfinite(stream).all())}"
            )
            assert torch.isfinite(stream).all()
            del layer, state
            gc.collect()

        mixer_state = load_state(weight_map, root, "model.language_model.hyper_connection_mixer.")
        with torch.device("meta"):
            mixer = Qwen4GatedResidual(text_config, use_combine=False)
        mixer = mixer.to_empty(device="cpu")
        mixer.load_state_dict(mixer_state, strict=True)
        hidden_out = mixer.eval()(stream)
        logits = torch.nn.functional.linear(hidden_out.to(torch.bfloat16), embedding.weight.to(torch.bfloat16)).float()
    top = logits[0, -1].topk(5)
    print(f"LOGITS shape={tuple(logits.shape)} std={float(logits.std()):.4f} finite={bool(torch.isfinite(logits).all())}")
    print(f"TOPK indices={top.indices.tolist()} values={[round(v, 3) for v in top.values.tolist()]}")
    assert torch.isfinite(logits).all()
    assert logits.shape[-1] == embedding.weight.shape[0]
