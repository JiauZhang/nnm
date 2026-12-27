import torch
from conippets.config import Config

from nnm.models.gemma4 import Gemma4ForConditionalGeneration


def small_config():
    return {
        "model_type": "gemma4",
        "image_token_id": 10,
        "video_token_id": 11,
        "audio_token_id": 12,
        "boi_token_id": 8,
        "eoi_token_id": 9,
        "boa_token_id": 13,
        "eoa_token_index": 14,
        "eoa_token_id": 14,
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 12,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "sliding_window": 4,
            "num_kv_shared_layers": 2,
            "use_double_wide_mlp": True,
            "hidden_size_per_layer_input": 8,
            "vocab_size_per_layer_input": 64,
            "hidden_activation": "gelu_pytorch_tanh",
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "pad_token_id": 0,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            },
        },
        "vision_config": {
            "model_type": "gemma4_vision",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 16,
            "patch_size": 4,
            "pooling_kernel_size": 2,
            "position_embedding_size": 64,
            "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh",
            "rope_parameters": {"rope_type": "default", "rope_theta": 100.0},
            "use_clipped_linears": True,
        },
        "audio_config": {
            "model_type": "gemma4_audio",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "subsampling_conv_channels": [16, 8],
            "conv_kernel_size": 3,
            "attention_chunk_size": 4,
            "attention_context_left": 5,
            "attention_context_right": 0,
            "output_proj_dims": 32,
            "rms_norm_eps": 1e-6,
            "use_clipped_linears": True,
        },
    }


def make_pair():
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration as Reference

    reference = Reference(Gemma4Config.from_dict(small_config())).eval()
    reference.config._attn_implementation = "eager"
    model = Gemma4ForConditionalGeneration(Config.from_dict(reference.config.to_dict())).eval()
    state = reference.state_dict()
    ours = model.state_dict()
    assert set(state) <= set(ours) | {"lm_head.weight"}
    for key, value in state.items():
        if key == "lm_head.weight":
            continue
        assert tuple(value.shape) == tuple(ours[key].shape), key
        ours[key].copy_(value)
    model.lm_head.weight = model.model.language_model.embed_tokens.weight
    return reference, model


def test_text_matches_transformers():
    reference, model = make_pair()
    ids = torch.tensor([[2, 5, 7, 3, 6, 1, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]])
    with torch.no_grad():
        expected = reference(input_ids=ids, attention_mask=mask).logits
        actual = model(input_ids=ids, attention_mask=mask)[0]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_kv_sharing_and_padding_invariance():
    reference, model = make_pair()
    ids = torch.tensor([[2, 5, 7, 3, 6, 1, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]])
    with torch.no_grad():
        expected = reference(input_ids=ids, attention_mask=mask).logits
        actual = model(input_ids=ids, attention_mask=mask)[0]
        ids[0, 6] = 17
        ids[0, 7] = 23
        actual_permuted = model(input_ids=ids, attention_mask=mask)[0]
    torch.testing.assert_close(actual_permuted[:, :6], actual[:, :6], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_vision_and_audio_match_transformers():
    reference, model = make_pair()
    torch.manual_seed(0)
    patches = 16
    pixel_values = torch.rand(1, patches, 3 * 4**2)
    pixel_position_ids = torch.tensor([[[x, y] for y in range(4) for x in range(4)]])
    input_features = torch.rand(1, 32, 16)
    input_features_mask = torch.ones(1, 32, dtype=torch.bool)
    input_features_mask[0, 16:] = False
    ids = torch.tensor([[2, 10, 10, 10, 10, 3, 12, 12, 12, 12, 5]])
    with torch.no_grad():
        expected = reference(
            input_ids=ids,
            pixel_values=pixel_values,
            image_position_ids=pixel_position_ids,
            input_features=input_features,
            input_features_mask=input_features_mask,
        ).logits
        actual = model(
            input_ids=ids,
            pixel_values=pixel_values,
            image_position_ids=pixel_position_ids,
            input_features=input_features,
            input_features_mask=input_features_mask,
        )[0]
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
