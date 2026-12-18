import torch

from conippets.config import Config
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE, rotary_inv_freq
from nnm.models.t5gemma import T5GemmaEncoderModel


def t5gemma_config(**overrides):
    values = dict(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=64,
        hidden_activation="gelu_pytorch_tanh",
        rms_norm_eps=1e-6,
        attention_bias=False,
        attn_logit_softcapping=50.0,
        query_pre_attn_scalar=16,
        rope_theta=10000.0,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4,
        pad_token_id=0,
    )
    values.update(overrides)
    return Config(**values)


def test_encoder_output_shape():
    model = T5GemmaEncoderModel(t5gemma_config()).eval()
    with torch.no_grad():
        hidden = model(torch.randint(1, 64, (2, 9)))
    assert tuple(hidden.shape) == (2, 9, 32)


def test_embedding_is_scaled_by_sqrt_hidden():
    model = T5GemmaEncoderModel(t5gemma_config(num_hidden_layers=0)).eval()
    ids = torch.tensor([[3, 5]])
    with torch.no_grad():
        out = model(ids)
    expected = model.encoder.norm(model.encoder.embed_tokens(ids) * (32**0.5))
    assert torch.allclose(out, expected)


def test_norm_is_zero_centred():
    norm = RMSNorm(8, eps=1e-6, zero_centered=True)
    x = torch.randn(2, 8)
    reference = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(norm(x), reference, atol=1e-6)


def test_padding_does_not_leak_into_real_tokens():
    model = T5GemmaEncoderModel(t5gemma_config()).eval()
    ids = torch.tensor([[3, 5, 7, 9]])
    mask = torch.tensor([[1, 1, 0, 0]])
    with torch.no_grad():
        first = model(ids, attention_mask=mask)
        ids[0, 2] = 11
        second = model(ids, attention_mask=mask)
    assert torch.allclose(first[:, :2], second[:, :2], atol=1e-5)
    assert torch.allclose(first[:, :2], model(torch.tensor([[3, 5]]))[:, :2], atol=1e-5)


def test_sliding_layer_ignores_tokens_past_the_window():
    config = t5gemma_config(num_hidden_layers=1, layer_types=["sliding_attention"], sliding_window=4)
    model = T5GemmaEncoderModel(config).eval()
    ids = torch.tensor([[3, 5, 7, 9, 2, 4, 6, 8]])
    with torch.no_grad():
        first = model(ids)
        ids[0, 7] = 1
        second = model(ids)
    assert torch.allclose(first[:, 0], second[:, 0], atol=1e-5)
    assert not torch.allclose(first[:, 3], second[:, 3], atol=1e-5)


def test_rotary_table_covers_full_head():
    cos, sin = RoPE(rotary_inv_freq(16, 10000.0))(torch.arange(5))
    assert tuple(cos.shape) == (5, 16)
    assert torch.allclose(cos[..., :8], cos[..., 8:])


def test_matches_the_transformers_reference():
    from transformers import T5GemmaConfig, T5GemmaModuleConfig
    from transformers.models.t5gemma import T5GemmaEncoderModel as ReferenceEncoder

    config = t5gemma_config()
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
        max_position_embeddings=64,
        sliding_window=config.sliding_window,
        layer_types=config.layer_types,
        hidden_activation=config.hidden_activation,
        pad_token_id=config.pad_token_id,
    )
    reference_config = T5GemmaConfig(encoder=T5GemmaModuleConfig(**fields).to_dict(), is_encoder_decoder=False)
    reference = ReferenceEncoder(reference_config).eval().float()
    model = T5GemmaEncoderModel(config).eval().float()
    model.load_state_dict(reference.state_dict(), strict=True)
    ids = torch.randint(1, 64, (2, 9))
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0]])
    with torch.no_grad():
        ours = model(ids, attention_mask=mask)
        theirs = reference(ids, attention_mask=mask).last_hidden_state
    assert torch.allclose(ours, theirs, atol=1e-5, rtol=1e-4), float((ours - theirs).abs().max())


def test_upstream_checkpoint_prefix_is_mapped(tmp_path):
    import json
    from safetensors.torch import save_file
    from nnm.models.t5gemma import T5GemmaEncoderModel

    config = t5gemma_config(num_hidden_layers=1)
    (tmp_path / "config.json").write_text(json.dumps(dict(config)))
    model = T5GemmaEncoderModel(config).eval()
    state = {f"model.{key}": value.contiguous() for key, value in model.state_dict().items()}
    state["model.decoder.lm_head.weight"] = torch.zeros(4, 4)
    state["lm_head.weight"] = torch.zeros(4, 4)
    save_file(state, str(tmp_path / "model.safetensors"))
    loaded = T5GemmaEncoderModel.from_pretrained(str(tmp_path), weights={"device": "cpu", "strict": True}).eval()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)
