import gc
import json
import math
import os
from pathlib import Path

import pytest
import torch
from conippets.config import Config
from torch import nn

from nnm.models.gemma4 import Gemma4ForConditionalGeneration


def _header_size(path):
    with open(path, "rb") as handle:
        return int.from_bytes(handle.read(8), "little")


def _header(path):
    size = _header_size(path)
    with open(path, "rb") as handle:
        handle.seek(8)
        return json.loads(handle.read(size))


def _shard_map(directory):
    index = Path(directory) / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    return {key: "model.safetensors" for key in _header(Path(directory) / "model.safetensors") if key != "__metadata__"}


def _read_rows(path, header, key, rows):
    info = header[key]
    dtype = info["dtype"]
    shape = info["shape"]
    start = info["data_offsets"][0]
    elem_size = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}[dtype]
    torch_dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}[dtype]
    row_bytes = math.prod(shape[1:]) * elem_size
    offsets = 8 + _header_size(path) + start
    out = torch.empty((len(rows), *shape[1:]), dtype=torch_dtype)
    with open(path, "rb") as handle:
        for index, row in enumerate(rows):
            handle.seek(offsets + int(row) * row_bytes)
            out[index] = torch.frombuffer(bytearray(handle.read(row_bytes)), dtype=torch_dtype).reshape(shape[1:])
    return out.float()


def _read_keys(directory, weight_map, names, strip=""):
    from safetensors.torch import safe_open  # noqa: PLC0415

    keys = [key for key in names if key in weight_map]
    assert len(keys) == len(names), set(names) - set(keys)
    shards = sorted({weight_map[key] for key in keys})
    tensors = {}
    for shard in shards:
        with safe_open(os.path.join(directory, shard), framework="pt", device="cpu") as handle:
            for key in keys:
                if weight_map[key] == shard:
                    tensors[key[len(strip) :]] = handle.get_tensor(key).float()
    return tensors


def _to_meta(module, state):
    with torch.device("meta"):
        model = module()
    expected = set(model.state_dict())
    filtered = {key: value for key, value in state.items() if key in expected}
    missing, unexpected = model.load_state_dict(filtered, strict=False, assign=True)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return model


@pytest.mark.pretrained
def test_checkpoint_keys_and_shapes(require_model_path):
    config = Config.from_json(os.path.join(require_model_path, "config.json"))
    with torch.device("meta"):
        model = Gemma4ForConditionalGeneration(config)
    state = model.state_dict()
    weight_map = _shard_map(require_model_path)
    header = _header(Path(require_model_path) / next(iter(set(weight_map.values()))))
    assert set(state) - {"lm_head.weight"} == set(weight_map)
    wrong = [
        (key, list(value.shape), header[key]["shape"])
        for key, value in state.items()
        if key in header and list(value.shape) != header[key]["shape"]
    ]
    assert not wrong, wrong[:5]


@pytest.mark.pretrained
def test_full_text_chain_matches_upstream(require_model_path):
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration as Reference
    from transformers.cache_utils import KVSharingDict
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    reference_config = Gemma4Config.from_pretrained(require_model_path)
    reference_config._attn_implementation = "eager"
    text_config = reference_config.text_config
    config = Config.from_dict(reference_config.to_dict())
    weight_map = _shard_map(require_model_path)
    shard_path = Path(require_model_path) / "model.safetensors"
    header = _header(shard_path)

    ids = torch.tensor([[2, 5, 7, 3, 6, 1, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]])
    position_ids = torch.arange(ids.shape[1], device=ids.device)[None]

    with torch.device("meta"):
        hf_text = Reference(reference_config).model.language_model
        nnm_model = Gemma4ForConditionalGeneration(config)
    nnm_text = nnm_model.model.language_model

    embedding_rows = list(range(int(ids.max()) + 1))
    embed_key = "model.language_model.embed_tokens.weight"
    ple_key = "model.language_model.embed_tokens_per_layer.weight"
    embeddings = {
        "embed_tokens.weight": _read_rows(shard_path, header, embed_key, embedding_rows),
        "embed_tokens_per_layer.weight": _read_rows(shard_path, header, ple_key, embedding_rows),
    }
    embeddings.update(
        _read_keys(
            require_model_path,
            weight_map,
            [
                "model.language_model.per_layer_model_projection.weight",
                "model.language_model.per_layer_projection_norm.weight",
                "model.language_model.norm.weight",
            ],
            strip="model.language_model.",
        )
    )

    hf_text.embed_tokens.weight = nn.Parameter(embeddings["embed_tokens.weight"], requires_grad=False)
    hf_text.embed_tokens.embed_scale = torch.tensor(text_config.hidden_size**0.5)
    nnm_text.embed_tokens.weight = hf_text.embed_tokens.weight
    nnm_text.embed_tokens.embed_scale = hf_text.embed_tokens.embed_scale
    hf_text.embed_tokens_per_layer.weight = nn.Parameter(embeddings["embed_tokens_per_layer.weight"], requires_grad=False)
    hf_text.embed_tokens_per_layer.embed_scale = torch.tensor(config.text_config.hidden_size_per_layer_input**0.5)
    nnm_text.embed_tokens_per_layer.weight = hf_text.embed_tokens_per_layer.weight
    nnm_text.embed_tokens_per_layer.embed_scale = hf_text.embed_tokens_per_layer.embed_scale
    hf_text.per_layer_model_projection.weight = nn.Parameter(
        embeddings["per_layer_model_projection.weight"], requires_grad=False
    )
    nnm_text.per_layer_model_projection.weight = hf_text.per_layer_model_projection.weight
    hf_text.per_layer_projection_norm.weight = nn.Parameter(embeddings["per_layer_projection_norm.weight"], requires_grad=False)
    nnm_text.per_layer_projection_norm.weight = hf_text.per_layer_projection_norm.weight
    hf_text.norm.weight = nn.Parameter(embeddings["norm.weight"], requires_grad=False)
    nnm_text.norm.weight = hf_text.norm.weight

    inputs_embeds = hf_text.embed_tokens(ids)
    per_layer_inputs = hf_text.project_per_layer_inputs(inputs_embeds, hf_text.get_per_layer_inputs(ids))
    mask_kwargs = {
        "config": text_config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": None,
        "position_ids": position_ids,
    }
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
    }
    rotary = Gemma4TextRotaryEmbedding(text_config)
    position_embeddings = {kind: rotary(inputs_embeds, position_ids, kind) for kind in text_config.layer_types}
    shared_kv_states = KVSharingDict()

    hidden = inputs_embeds
    worst = 0.0
    max_layer = -1
    for index in range(text_config.num_hidden_layers):
        prefix = f"model.language_model.layers.{index}."
        layer_state = _read_keys(
            require_model_path, weight_map, [key for key in weight_map if key.startswith(prefix)], strip=prefix
        )
        hf_layer = _to_meta(lambda: hf_text.layers[index].__class__(text_config, index), layer_state)
        nnm_layer = _to_meta(lambda: nnm_text.layers[index].__class__(config.text_config, index, nnm_text.modes), layer_state)
        kind = text_config.layer_types[index]
        ple = per_layer_inputs[:, :, index, :]
        with torch.no_grad():
            expected = hf_layer(
                hidden,
                ple,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings[kind],
                attention_mask=masks[kind],
                position_ids=position_ids,
            )
            actual = nnm_layer(
                hidden,
                per_layer_input=ple,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings[kind],
                attn_mask=masks[kind],
            )
        delta = float((actual - expected).abs().max())
        if delta > worst:
            worst, max_layer = delta, index
        hidden = expected
        del hf_layer, nnm_layer, layer_state
        gc.collect()

    expected_final = hf_text.norm(hidden)
    actual_final = nnm_text.norm(hidden)
    print(f"GEMMA4 chain layers={text_config.num_hidden_layers} worst={worst:.3e} layer={max_layer}")
    torch.testing.assert_close(actual_final, expected_final, atol=2e-3, rtol=2e-3)


@pytest.mark.pretrained
def test_vision_and_audio_match_upstream(require_model_path):
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration as Reference
    from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioRelPositionalEncoding, Gemma4VisionRotaryEmbedding

    from nnm.models.gemma4.audio import Gemma4AudioRelPositionalEncoding as NnmAudioRelPositionalEncoding

    reference_config = Gemma4Config.from_pretrained(require_model_path)
    reference_config._attn_implementation = "eager"
    config = Config.from_dict(reference_config.to_dict())
    weight_map = _shard_map(require_model_path)

    with torch.device("meta"):
        hf = Reference(reference_config).eval()
        ours = Gemma4ForConditionalGeneration(config).eval()

    vision_rope = Gemma4VisionRotaryEmbedding(reference_config.vision_config)
    for model in (hf, ours):
        rope = model.model.vision_tower.encoder.rotary_emb
        rope.inv_freq = vision_rope.inv_freq
        rope.original_inv_freq = vision_rope.original_inv_freq

    audio_rel_pos = NnmAudioRelPositionalEncoding(config.audio_config)
    hf_audio_rel_pos = Gemma4AudioRelPositionalEncoding(reference_config.audio_config)
    hf.model.audio_tower.rel_pos_enc.inv_timescales = hf_audio_rel_pos.inv_timescales
    ours.model.audio_tower.rel_pos_enc.inv_timescales = audio_rel_pos.inv_timescales
    softcap = torch.tensor(reference_config.audio_config.attention_logit_cap)
    for layer in hf.model.audio_tower.layers:
        layer.self_attn.softcap = softcap
    for layer in ours.model.audio_tower.layers:
        layer.self_attn.softcap = softcap

    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        prefix = f"model.{attr}."
        state = _read_keys(require_model_path, weight_map, [key for key in weight_map if key.startswith(prefix)], strip=prefix)
        for model in (hf, ours):
            missing, unexpected = getattr(model.model, attr).load_state_dict(state, strict=False, assign=True)
            assert not missing and not unexpected, (attr, missing[:5], unexpected[:5])

    torch.manual_seed(0)
    patches = 6 * 6
    pixel_values = torch.rand(1, patches, 3 * reference_config.vision_config.patch_size**2)
    pixel_position_ids = torch.tensor([[[x, y] for y in range(6) for x in range(6)]])
    with torch.no_grad():
        hf_vision = hf.model.embed_vision(hf.model.vision_tower(pixel_values, pixel_position_ids).last_hidden_state)
        ours_vision = ours.model.embed_vision(ours.model.vision_tower(pixel_values, pixel_position_ids))
    print(f"GEMMA4 vision delta={float((ours_vision - hf_vision).abs().max()):.3e}")
    torch.testing.assert_close(ours_vision, hf_vision, atol=2e-3, rtol=2e-3)

    input_features = torch.rand(1, 64, reference_config.audio_config.subsampling_conv_channels[0])
    input_features_mask = torch.ones(1, 64, dtype=torch.bool)
    input_features_mask[0, 16:] = False
    with torch.no_grad():
        hf_audio_out = hf.model.audio_tower(input_features, input_features_mask)
        hf_audio = hf.model.embed_audio(hf_audio_out.last_hidden_state[hf_audio_out.attention_mask.bool()])
        ours_audio, output_mask = ours.model.get_audio_features(input_features, input_features_mask)
        ours_audio = ours_audio[output_mask.bool().to(ours_audio.device)]
    print(f"GEMMA4 audio delta={float((ours_audio - hf_audio).abs().max()):.3e}")
    torch.testing.assert_close(ours_audio, hf_audio, atol=2e-3, rtol=2e-3)


@pytest.mark.pretrained
def test_strict_load_and_forward_on_real_weights(require_model_path):
    model = Gemma4ForConditionalGeneration.from_pretrained(
        require_model_path,
        weights={"strict": True, "device": "cpu", "dtype": torch.bfloat16, "low_cpu_mem_usage": True},
    ).eval()
    ids = torch.tensor([[2, 5, 7, 3, 6, 1]])
    with torch.no_grad():
        logits, _ = model(input_ids=ids)
    print(f"GEMMA4 loaded logits={tuple(logits.shape)} std={float(logits.float().std()):.4f}")
    assert logits.shape == (1, ids.shape[1], model.config.text_config.vocab_size)
    assert torch.isfinite(logits).all()
