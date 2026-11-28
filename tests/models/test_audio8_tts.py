import torch
from conippets.config import Config

from nnm.cache import KVCache, MambaState
from nnm.models.audio8_tts import Audio8TTS


def build_model():
    config = Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        max_seq_len=64,
        rms_norm_eps=1e-5,
        norm_eps=1e-5,
        hidden_act="silu",
        rope_theta=10000.0,
        rope_base=10000.0,
        pad_token_id=0,
        eos_token_id=127,
        embedding_multiplier=0.1,
        mamba_d_ssm=64,
        mamba_d_head=16,
        mamba_d_state=16,
        mamba_n_heads=4,
        mamba_n_groups=1,
        mamba_d_conv=4,
        mamba_chunk_size=8,
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        projectors_bias=False,
        mlp_bias=False,
        n_fast_layer=2,
        fast_dim=32,
        fast_n_head=4,
        fast_n_local_heads=2,
        fast_head_dim=8,
        fast_intermediate_size=64,
        fast_attention_qkv_bias=False,
        fast_attention_o_bias=False,
        codebook_size=32,
        num_codebooks=3,
        semantic_begin_id=100,
        semantic_end_id=110,
        ras_window_size=4,
        ras_top_p=0.9,
        ras_temperature=1.0,
    )
    torch.manual_seed(0)
    return Audio8TTS(config).eval()


def prompt_ids():
    return torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long)


def test_cache_mixes_mamba_and_attention_layers():
    model = build_model()
    cache = model.create_cache(32)
    assert len(cache) == 2 * model.config.num_hidden_layers
    assert isinstance(cache[0], MambaState)
    assert isinstance(cache[1], KVCache)


def test_greedy_generation_matches_teacher_forcing():
    model = build_model()
    prefix = prompt_ids()
    empty = torch.zeros((1, 0), dtype=torch.long)
    with torch.no_grad():
        codes, lengths = model.generate(
            prefix,
            torch.ones((1, prefix.shape[1]), dtype=torch.long),
            empty,
            empty,
            max_new_tokens=4,
            do_sample=False,
        )
    assert codes.shape[0] == 1 and codes.shape[1] == model.num_codebooks
    assert int(lengths[0]) > 0

    steps = int(lengths[0])
    rows = torch.zeros((1, model.num_codebooks + 1, prefix.shape[1] + steps), dtype=torch.long)
    rows[0, 0, : prefix.shape[1]] = prefix[0]
    for step in range(steps):
        rows[0, 0, prefix.shape[1] + step] = codes[0, 0, step] + model.semantic_begin_id
        rows[0, 1:, prefix.shape[1] + step] = codes[0, :, step]
    with torch.no_grad():
        logits, _ = model(rows)
    predicted = logits[0, prefix.shape[1] - 1 : prefix.shape[1] - 1 + steps].argmax(-1)
    assert torch.equal(predicted, codes[0, 0, :steps])


def test_generate_requires_prompt_below_context():
    model = build_model()
    prefix = torch.zeros((1, 64), dtype=torch.long)
    empty = torch.zeros((1, 0), dtype=torch.long)
    try:
        model.generate(prefix, torch.ones((1, 64), dtype=torch.long), empty, empty, max_new_tokens=1)
    except ValueError as error:
        assert "prompt length" in str(error)
    else:
        raise AssertionError("expected prompt length validation")
