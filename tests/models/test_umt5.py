import torch

from conippets.config import Config
from nnm.models.umt5 import UmT5Block, UmT5Encoder


def umt5_config(**overrides):
    values = dict(
        vocab_size=64,
        dim=32,
        dim_attn=32,
        dim_ffn=64,
        num_heads=2,
        num_layers=2,
        num_buckets=8,
        max_distance=16,
        shared_pos=False,
    )
    values.update(overrides)
    return Config(**values)


def test_encoder_shape_and_padding_are_invariant():
    model = UmT5Encoder(umt5_config()).eval()
    ids = torch.tensor([[3, 5, 7, 9]])
    mask = torch.tensor([[1, 1, 0, 0]])
    with torch.no_grad():
        full = model(torch.tensor([[3, 5]]))
        masked = model(ids, attention_mask=mask)
        changed = model(torch.tensor([[3, 5, 11, 12]]), attention_mask=mask)
    assert tuple(full.shape) == (1, 2, 32)
    assert torch.allclose(full[:, :2], masked[:, :2], atol=1e-5)
    assert torch.allclose(masked[:, :2], changed[:, :2], atol=1e-5)


def test_each_layer_has_its_own_relative_bias():
    model = UmT5Encoder(umt5_config()).eval()
    assert model.blocks[0].pos_embedding.embedding.weight.shape == (8, 2)
    assert model.blocks[1].pos_embedding is not model.blocks[0].pos_embedding


def test_block_matches_the_transformers_reference():
    from transformers import UMT5Config
    from transformers.models.umt5.modeling_umt5 import UMT5Block as ReferenceBlock

    torch.manual_seed(0)
    config = umt5_config()
    reference_config = UMT5Config(
        vocab_size=config.vocab_size,
        d_model=config.dim,
        d_kv=config.dim_attn // config.num_heads,
        d_ff=config.dim_ffn,
        num_layers=1,
        num_heads=config.num_heads,
        relative_attention_num_buckets=config.num_buckets,
        relative_attention_max_distance=config.max_distance,
        feed_forward_proj="gated-gelu",
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
        tie_word_embeddings=False,
    )
    reference_config._attn_implementation = "eager"
    reference = ReferenceBlock(reference_config).eval().float()
    block = UmT5Block(
        config.dim, config.dim_attn, config.dim_ffn, config.num_heads, config.num_buckets, max_distance=config.max_distance
    )
    block = block.eval().float()
    block.load_state_dict(
        {
            "norm1.weight": reference.layer[0].layer_norm.weight,
            "attn.q.weight": reference.layer[0].SelfAttention.q.weight,
            "attn.k.weight": reference.layer[0].SelfAttention.k.weight,
            "attn.v.weight": reference.layer[0].SelfAttention.v.weight,
            "attn.o.weight": reference.layer[0].SelfAttention.o.weight,
            "pos_embedding.embedding.weight": reference.layer[0].SelfAttention.relative_attention_bias.weight,
            "norm2.weight": reference.layer[1].layer_norm.weight,
            "ffn.gate.0.weight": reference.layer[1].DenseReluDense.wi_0.weight,
            "ffn.fc1.weight": reference.layer[1].DenseReluDense.wi_1.weight,
            "ffn.fc2.weight": reference.layer[1].DenseReluDense.wo.weight,
        },
        strict=True,
    )
    hidden = torch.randn(2, 7, config.dim)
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]])
    additive = torch.where(mask.bool()[:, None, None, :], 0.0, torch.finfo(torch.float32).min)
    with torch.no_grad():
        ours = block(hidden, mask=mask)
        theirs = reference(hidden, attention_mask=additive)
    if isinstance(theirs, tuple):
        theirs = theirs[0]
    assert torch.allclose(ours, theirs, atol=1e-4, rtol=1e-4), float((ours - theirs).abs().max())
