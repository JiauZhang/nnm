import torch
from conippets.config import Config

from nnm.cache import MambaState
from nnm.layers.mamba import Mamba2Mixer


def build_mixer():
    config = Config(
        hidden_size=32,
        mamba_n_heads=4,
        mamba_d_head=16,
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_n_groups=1,
        mamba_d_ssm=64,
        mamba_chunk_size=8,
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        projectors_bias=False,
    )
    return Mamba2Mixer(config).eval()


def test_cached_prefill_matches_stateless_forward():
    mixer = build_mixer()
    torch.manual_seed(0)
    hidden = torch.randn(1, 19, 32)
    with torch.no_grad():
        expected = mixer(hidden)
        state = MambaState()
        actual = mixer(hidden, state=state)
    assert torch.equal(actual, expected)
    assert state.conv_state.shape[-1] == 4


def test_incremental_step_matches_full_scan():
    mixer = build_mixer()
    torch.manual_seed(1)
    prefill = torch.randn(1, 19, 32)
    token = torch.randn(1, 1, 32)
    with torch.no_grad():
        full = mixer(torch.cat([prefill, token], dim=1))
        state = MambaState()
        mixer(prefill, state=state)
        step = mixer(token, state=state)
    torch.testing.assert_close(step[:, 0], full[:, -1], rtol=1e-5, atol=1e-6)


def test_state_is_reused_and_cleared():
    mixer = build_mixer()
    torch.manual_seed(2)
    hidden = torch.randn(1, 5, 32)
    with torch.no_grad():
        state = MambaState()
        mixer(hidden, state=state)
        first = state.ssm_state.clone()
        mixer(torch.randn(1, 1, 32), state=state)
    assert not torch.equal(first, state.ssm_state)
    state.clear()
    assert state.is_empty()
