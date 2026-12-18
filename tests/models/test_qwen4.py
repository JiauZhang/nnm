import torch

from conippets.config import Config
from nnm.models.qwen4 import Qwen4LM, select_block_indices


def qwen4_config(**overrides):
    values = dict(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=32,
        rms_norm_eps=1e-6,
        hc_count=2,
        hc_lowrank=8,
        rope_parameters={"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=4,
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4,
        seed=1234,
        eos_token_id=1,
    )
    values.update(overrides)
    return Config(**values)


def test_forward_shape():
    model = Qwen4LM(qwen4_config()).eval()
    with torch.no_grad():
        logits = model(torch.randint(0, 128, (2, 9)))
    assert tuple(logits.shape) == (2, 9, 128)


def test_indexer_never_reads_future_tokens():
    scores = torch.randn(2, 12, 3)
    indices = select_block_indices(scores, group_size=4, budget=8, length=12)
    positions = torch.arange(12)[None, :, None]
    assert (indices < (positions + 1)).all()


def test_linear_attention_streams_use_four_way_mixing():
    config = qwen4_config(num_hidden_layers=1, layer_types=["linear_attention"])
    model = Qwen4LM(config).eval()
    assert model.model.layers[0].self_attn is None
    assert model.model.hc_count == 2


def test_mtp_fuses_hidden_and_next_embedding():
    from nnm.models.qwen4 import Qwen4MTP

    config = qwen4_config(mtp_num_hidden_layers=1)
    model = Qwen4LM(config).eval()
    mtp = Qwen4MTP(config).eval()
    ids = torch.randint(0, 128, (2, 7))
    with torch.no_grad():
        hidden, streams = model.model(ids, return_streams=True)
        cos, sin = model.model.rotary(torch.arange(7)[None].expand(2, -1))
        out = mtp(streams, model.model.embed_tokens(ids), cos, sin)
    assert tuple(out.shape) == (2, 7, 64)


def test_rotary_uses_half_split_pairing():
    from nnm.models.qwen4 import Qwen4Rotary, apply_rotary

    rotary = Qwen4Rotary(qwen4_config())
    cos, sin = rotary(torch.arange(4)[None])
    width = int(qwen4_config().head_dim * qwen4_config().rope_parameters["partial_rotary_factor"])
    assert tuple(cos.shape) == (1, 4, width)
    hidden = torch.randn(1, 4, 1, 16)
    rotated = apply_rotary(hidden, cos, sin)
    half = width // 2
    first, second = hidden[..., :half], hidden[..., half:width]
    unit_cos, unit_sin = cos[:, :, None], sin[:, :, None]
    expected_first = first * unit_cos[..., :half] - second * unit_sin[..., :half]
    assert torch.allclose(rotated[..., :half], expected_first, atol=1e-6)
    assert torch.allclose(rotated[..., width:], hidden[..., width:], atol=1e-6)


def test_conditional_generation_scatters_image_features():
    from nnm.models.qwen4.vl import Qwen4VLM

    text = qwen4_config(num_hidden_layers=2, layer_types=["linear_attention", "indexed_attention"], mtp_num_hidden_layers=1)
    vision = Config(
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        depth=2,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=64,
        num_position_embeddings=64,
        hidden_act="gelu_pytorch_tanh",
        rope_parameters={"rope_theta": 10000.0, "rope_type": "axial"},
    )
    model = Qwen4VLM(Config(text_config=text, vision_config=vision)).eval()
    ids = torch.tensor([[1, 5, 7, 7, 7, 7, 9, 2]])
    types = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0]])
    grid = torch.tensor([[1, 4, 4]])
    pixels = torch.randn(16, 3 * 2 * 16 * 16)
    with torch.no_grad():
        text_only = model(ids)
        with_image = model(ids, pixel_values=pixels, grid_thw=grid, token_types=types)
    assert tuple(with_image.shape) == (1, 8, 128)
    assert not torch.allclose(text_only[:, 2:6], with_image[:, 2:6])
    assert torch.allclose(text_only[:, :2], with_image[:, :2])


def test_save_pretrained_roundtrip(tmp_path):
    import torch
    from nnm.models.qwen4 import Qwen4LM, Qwen4VLM

    text = qwen4_config(num_hidden_layers=1, layer_types=["linear_attention"], mtp_num_hidden_layers=1)
    vision = Config(
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        depth=1,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=64,
        num_position_embeddings=64,
        hidden_act="gelu_pytorch_tanh",
        rope_parameters={"rope_theta": 10000.0, "rope_type": "axial"},
    )
    for source, directory in (
        (Qwen4LM(text), tmp_path / "lm"),
        (Qwen4VLM(Config(text_config=text, vision_config=vision)), tmp_path / "vlm"),
    ):
        source.save_pretrained(directory)
        loaded = type(source).from_pretrained(str(directory), weights={"device": "cpu"}).eval()
        for key, value in source.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[key], value)
