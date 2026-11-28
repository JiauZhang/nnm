import torch
from conippets.config import Config

from nnm.cache import Mamba3State
from nnm.layers.mamba import Mamba3Mixer


def build_mixer(rank=1):
    config = Config(
        hidden_size=32,
        mamba3_d_state=8,
        mamba3_headdim=8,
        mamba3_nheads=4,
        mamba3_n_groups=1,
        mamba3_mimo_rank=rank,
        mamba3_A_floor=1e-4,
        mamba3_rope_fraction=0.5,
        mamba3_chunk_size=8,
    )
    torch.manual_seed(0)
    return Mamba3Mixer(config).eval()


def test_shapes_and_state():
    mixer = build_mixer()
    hidden = torch.randn(2, 5, 32)
    state = Mamba3State()
    with torch.no_grad():
        output = mixer(hidden, state=state)
    assert tuple(output.shape) == (2, 5, 32)
    assert tuple(state.ssm_state.shape) == (2, 4, 8, 8)
    assert tuple(state.k_state.shape) == (2, 4, 1, 8)
    assert tuple(state.v_state.shape) == (2, 4, 8)
    assert float(state.angle_state.min()) >= 0.0
    assert float(state.angle_state.max()) < 2 * torch.pi


def test_incremental_step_matches_full_sequence():
    mixer = build_mixer()
    hidden = torch.randn(2, 9, 32)
    with torch.no_grad():
        full = mixer(hidden)
        state = Mamba3State()
        prefix = mixer(hidden[:, :5], state=state)
        step = mixer(hidden[:, 5:6], state=state)
    assert torch.equal(prefix, full[:, :5])
    assert torch.equal(step[:, 0], full[:, 5])


def test_mimo_rank_widens_the_state_write():
    mixer = build_mixer(rank=3)
    hidden = torch.randn(1, 6, 32)
    state = Mamba3State()
    with torch.no_grad():
        output = mixer(hidden, state=state)
    assert tuple(output.shape) == (1, 6, 32)
    assert tuple(state.k_state.shape) == (1, 4, 3, 8)


def test_state_round_trip_and_clear():
    mixer = build_mixer()
    hidden = torch.randn(1, 4, 32)
    with torch.no_grad():
        state = Mamba3State()
        first = mixer(hidden, state=state)
        repeated = mixer(hidden[:, :1], state=state)
    assert not torch.equal(first, repeated)
    state.clear()
    assert state.is_empty()


def test_gradients_reach_every_parameter():
    mixer = build_mixer()
    output = mixer(torch.randn(1, 3, 32))
    output.sum().backward()
    for name, parameter in mixer.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
