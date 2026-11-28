import torch
from torch import nn
from torch.nn import functional as F

from nnm.cache import Mamba3State
from nnm.layers.norm import RMSNorm


def mask_padding_states(hidden, attn_mask):
    """Zero the states of padded positions.

    Mirrors the upstream Mamba-2 helper, including its condition: the mask is only
    applied on a batched prefill (``batch > 1`` and more than one position). This
    keeps single-sequence generation bit-identical to the reference implementation.
    """
    if attn_mask is not None and attn_mask.shape[1] > 1 and attn_mask.shape[0] > 1:
        return (hidden * attn_mask[:, :, None]).to(hidden.dtype)
    return hidden


class Mamba2Mixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.mamba_n_heads
        self.head_dim = config.mamba_d_head
        self.d_state = config.mamba_d_state
        self.d_conv = config.mamba_d_conv
        self.n_groups = config.mamba_n_groups
        self.intermediate_size = config.mamba_d_ssm
        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.d_state
        self.chunk_size = config.mamba_chunk_size
        self.time_step_limit = getattr(config, "time_step_limit", (0.0, float("inf")))
        self.dt_bias = nn.Parameter(torch.ones(self.num_heads))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.num_heads + 1, dtype=torch.float)))
        self.D = nn.Parameter(torch.ones(self.num_heads))
        self.in_proj = nn.Linear(
            self.hidden_size, self.intermediate_size + self.conv_dim + self.num_heads, bias=config.mamba_proj_bias
        )
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.d_conv,
            groups=self.conv_dim,
            bias=config.mamba_conv_bias,
            padding=self.d_conv - 1,
        )
        self.out_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.projectors_bias)
        self.act = nn.SiLU()

    def _segment_sum(self, x):
        chunk_size = x.size(-1)
        x = x[..., None].expand(*x.size(), chunk_size)
        mask = torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool), diagonal=-1)
        x = x.masked_fill(~mask, 0)
        segsum = torch.cumsum(x, dim=-2)
        mask = torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool), diagonal=0)
        return segsum.masked_fill(~mask, -torch.inf)

    def _pad_tensor(self, x, pad_size):
        if x.dim() == 3:
            return F.pad(x, (0, 0, 0, pad_size, 0, 0))
        return F.pad(x, (0, 0, 0, 0, 0, pad_size, 0, 0))

    def _reshape_chunks(self, x, pad_size, chunk_size):
        x = self._pad_tensor(x, pad_size)
        if x.dim() == 3:
            return x.reshape(x.shape[0], -1, chunk_size, x.shape[2])
        return x.reshape(x.shape[0], -1, chunk_size, x.shape[2], x.shape[3])

    def _expand_groups(self, tensor, batch):
        tensor = tensor.reshape(batch, self.n_groups, -1)[:, :, None, :]
        tensor = tensor.expand(batch, self.n_groups, self.num_heads // self.n_groups, -1)
        return tensor.reshape(batch, -1, tensor.shape[-1])

    def _step(self, x, B, C, dt, A, ssm_state):
        batch = x.shape[0]
        dt = dt[:, 0, :, None].expand(-1, -1, self.head_dim)
        A = A[:, None, None].expand(self.num_heads, self.head_dim, self.d_state).float()
        dA = torch.exp(dt[..., None] * A)
        B = self._expand_groups(B, batch)
        dB = dt[..., None] * B[..., None, :]
        x_reshaped = x.reshape(batch, self.num_heads, self.head_dim)
        dBx = dB * x_reshaped[..., None]
        ssm_state = ssm_state * dA + dBx
        C = self._expand_groups(C, batch)
        y = torch.bmm(
            ssm_state.reshape(batch * self.num_heads, self.head_dim, self.d_state),
            C.reshape(batch * self.num_heads, self.d_state, 1),
        )
        y = y.reshape(batch, self.num_heads, self.head_dim)
        D = self.D[:, None].expand(-1, self.head_dim)
        y = y + x_reshaped * D
        return y.reshape(batch, 1, -1), ssm_state

    def _scan(self, x, B, C, dt, A, seq_len):
        batch = x.shape[0]
        x = x.reshape(batch, seq_len, self.num_heads, self.head_dim).float()
        B = B.reshape(batch, seq_len, self.n_groups, self.d_state).float()
        C = C.reshape(batch, seq_len, self.n_groups, self.d_state).float()
        B = B.repeat_interleave(self.num_heads // self.n_groups, dim=2)
        C = C.repeat_interleave(self.num_heads // self.n_groups, dim=2)
        pad_size = (self.chunk_size - seq_len % self.chunk_size) % self.chunk_size

        D_residual = self.D[None, None, :, None] * self._pad_tensor(x, pad_size)
        x = x * dt[:, :, :, None]
        A = A[None, None, :] * dt
        x, A, B, C = [self._reshape_chunks(t, pad_size, self.chunk_size) for t in (x, A, B, C)]
        A = A.permute(0, 3, 1, 2)
        A_cumsum = torch.cumsum(A, dim=-1)
        L = torch.exp(self._segment_sum(A))
        G = (C[:, :, :, None, :, :] * B[:, :, None, :, :, :]).sum(dim=-1)
        M = (G[..., None] * L.permute(0, 2, 3, 4, 1)[..., None]).sum(dim=-1)
        y_diag = (M[..., None] * x[:, :, None]).sum(dim=3)
        decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
        B_decay = B * decay_states.permute(0, -2, -1, 1)[..., None]
        states = (B_decay[..., None, :] * x[..., None]).sum(dim=2)
        previous = torch.zeros_like(states[:, :1])
        states = torch.cat([previous, states], dim=1)
        decay_chunk = torch.exp(self._segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
        decay_chunk = decay_chunk.transpose(1, 3)
        new_states = (decay_chunk[..., None, None] * states[:, :, None]).sum(dim=1)
        states, ssm_state = new_states[:, :-1], new_states[:, -1]
        state_decay = torch.exp(A_cumsum)
        C_states = C[..., None, :] * states[:, :, None]
        y_off = C_states.sum(-1) * state_decay.permute(0, 2, 3, 1)[..., None]
        y = y_diag + y_off
        y = y.reshape(batch, -1, self.num_heads, self.head_dim) + D_residual
        if pad_size > 0:
            y = y[:, :seq_len]
        return y.reshape(batch, seq_len, -1), ssm_state

    def _conv(self, projected, conv_state):
        """Causal depthwise conv with an optional rolling window of raw inputs.

        ``conv_state`` always holds the last ``d_conv`` *pre-activation* inputs,
        matching the upstream cache layout so decode continues a prefill exactly.
        """
        seq_len = projected.shape[-1]
        if conv_state is not None and seq_len == 1:
            conv_state = torch.cat([conv_state[..., 1:], projected], dim=-1)
            convolved = torch.sum(conv_state * self.conv1d.weight.squeeze(1), dim=-1)
            if self.conv1d.bias is not None:
                convolved = convolved + self.conv1d.bias
            return self.act(convolved[:, :, None]), conv_state
        if seq_len >= self.d_conv:
            new_state = projected[..., -self.d_conv :]
        else:
            new_state = F.pad(projected, (self.d_conv - seq_len, 0))
        return self.act(self.conv1d(projected)[..., :seq_len]), new_state

    def forward(self, hidden, attn_mask=None, state=None):
        batch, seq_len, _ = hidden.shape
        projected = self.in_proj(mask_padding_states(hidden, attn_mask))
        gate, hidden_bc, dt = projected.split([self.intermediate_size, self.conv_dim, self.num_heads], dim=-1)
        conv_state = None if state is None else state.conv_state
        if state is None:
            convolved = self.act(self.conv1d(hidden_bc.transpose(1, 2))[..., :seq_len])
            conv_state = None
        else:
            convolved, conv_state = self._conv(hidden_bc.transpose(1, 2), conv_state)
        hidden_bc = mask_padding_states(convolved.transpose(1, 2), attn_mask)

        x, B, C = hidden_bc.split([self.intermediate_size, self.n_groups * self.d_state, self.n_groups * self.d_state], dim=-1)

        A = -torch.exp(self.A_log.float())
        dt = F.softplus(dt + self.dt_bias)
        dt = torch.clamp(dt, self.time_step_limit[0], self.time_step_limit[1])

        ssm_state = None if state is None else state.ssm_state
        if ssm_state is not None and seq_len == 1:
            y, ssm_state = self._step(x, B, C, dt, A, ssm_state)
        else:
            y, ssm_state = self._scan(x, B, C, dt, A, seq_len)
        if state is not None:
            state.update(conv_state, ssm_state)
        return self.out_proj(y * F.silu(gate))


class Mamba3Mixer(nn.Module):
    """Mamba-3 mixer: trapezoidal discretisation plus a rotating (complex) state.

    The recurrence below follows the reference decode kernel
    (``mamba3_siso_step.py``), which is the authoritative statement of the step::

        A     = clamp(-softplus(dd_A), max=-A_floor)
        dt    = softplus(dd_dt + dt_bias)
        alpha = exp(A * dt)
        gamma = dt * sigmoid(trap)                  # weight of the current token
        beta  = alpha * dt * (1 - sigmoid(trap))    # weight of the previous token
        angle = (angle + tanh(angle_proj) * dt * pi) mod 2pi
        k     = rotate(pairwise)(B_norm(B) + B_bias, angle)
        q     = rotate(pairwise)(C_norm(C) + C_bias, angle)
        S     = alpha * S + beta * v_prev (x) k_prev + gamma * v (x) k
        y     = S @ q + D * v,  then gated by silu(z)

    Two consequences of the trapezoid: the state absorbs the previous token with
    weight ``beta`` and the current one with ``gamma``, so a step needs the previous
    ``k`` and ``v``; and the per-state-dimension angle makes the state complex
    valued, which is what restores parity and modular arithmetic.

    ``mimo_rank`` widens the state write from an outer product to a rank-``R`` sum:
    ``v`` is up-projected by ``mimo_x``, each rank carries its own ``q``/``k`` bias,
    and all ranks share one state. ``mimo_rank == 1`` is SISO.
    """

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.d_state = config.mamba3_d_state
        self.headdim = config.mamba3_headdim
        self.nheads = config.mamba3_nheads
        self.n_groups = config.mamba3_n_groups
        self.rank = config.mamba3_mimo_rank
        self.A_floor = config.mamba3_A_floor
        self.d_inner = self.nheads * self.headdim
        self.num_rope_angles = int(self.d_state * config.mamba3_rope_fraction) // 2
        self.chunk_size = config.mamba3_chunk_size
        self.rope_pairs = self.d_state // 2

        projected = 2 * self.d_inner + 2 * self.d_state * self.n_groups * self.rank + 3 * self.nheads + self.num_rope_angles
        self.in_proj = nn.Linear(self.hidden_size, projected, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.nheads))
        self.B_bias = nn.Parameter(torch.ones(self.nheads, self.rank, self.d_state))
        self.C_bias = nn.Parameter(torch.ones(self.nheads, self.rank, self.d_state))
        self.B_norm = RMSNorm(self.d_state, eps=1e-5)
        self.C_norm = RMSNorm(self.d_state, eps=1e-5)
        self.mimo_x = nn.Parameter(torch.ones(self.nheads, self.rank, self.headdim) / self.rank)
        self.mimo_z = nn.Parameter(torch.ones(self.nheads, self.rank, self.headdim))
        self.mimo_o = nn.Parameter(torch.ones(self.nheads, self.rank, self.headdim) / self.rank)
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.out_proj = nn.Linear(self.d_inner, self.hidden_size, bias=False)

    def _rotate(self, tensor, angles):
        """Rotate adjacent dimension pairs up to the rope band, leave the rest alone."""
        if angles.shape[-1] < self.rope_pairs:
            angles = F.pad(angles, (0, self.rope_pairs - angles.shape[-1]))
        cos = torch.cos(angles)[..., None, :]
        sin = torch.sin(angles)[..., None, :]
        paired = tensor.reshape(*tensor.shape[:-1], self.rope_pairs, 2)
        first, second = paired.unbind(dim=-1)
        rotated = torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1)
        return rotated.flatten(-2)

    def _step(self, hidden, state):
        batch = hidden.shape[0]
        projected = self.in_proj(hidden)
        z, x, B, C, dd_dt, dd_A, trap, angle_proj = projected.split(
            [
                self.d_inner,
                self.d_inner,
                self.d_state * self.n_groups * self.rank,
                self.d_state * self.n_groups * self.rank,
                self.nheads,
                self.nheads,
                self.nheads,
                self.num_rope_angles,
            ],
            dim=-1,
        )
        z = z.reshape(batch, self.nheads, self.headdim)
        value = x.reshape(batch, self.nheads, 1, self.headdim)
        B = self.B_norm(B.reshape(batch, self.n_groups, self.rank, self.d_state))
        C = self.C_norm(C.reshape(batch, self.n_groups, self.rank, self.d_state))
        B = B.repeat_interleave(self.nheads // self.n_groups, dim=1)
        C = C.repeat_interleave(self.nheads // self.n_groups, dim=1)

        decay = torch.clamp(-F.softplus(dd_A.float()), max=-self.A_floor)
        dt = F.softplus(dd_dt + self.dt_bias)
        trap = torch.sigmoid(trap)
        alpha = torch.exp(decay * dt)
        gamma = dt * trap
        beta = alpha * dt * (1 - trap)

        increment = torch.tanh(angle_proj)[:, None, :] * dt[:, :, None] * torch.pi
        angles = torch.remainder(state.angle_state + increment, 2 * torch.pi)
        k = self._rotate(B + self.B_bias, angles)
        q = self._rotate(C + self.C_bias, angles)

        weighted = gamma[:, :, None, None] * (value * self.mimo_x[None])
        current = torch.einsum("bhrp,bhrn->bhpn", weighted, k)
        previous = torch.einsum("bhp,bhrn->bhpn", beta[:, :, None] * state.v_state, state.k_state)
        ssm_state = alpha[:, :, None, None] * state.ssm_state + current + previous

        out = torch.einsum("bhpn,bhrn->bhrp", ssm_state, q)
        out = out + self.D[None, :, None, None] * value
        gate = torch.einsum("bhp,hrp->bhrp", z, self.mimo_z)
        out = torch.einsum("bhrp,hrp->bhp", out * F.silu(gate), self.mimo_o)
        state.update(angles, ssm_state, k, value.reshape(batch, self.nheads, self.headdim))
        return self.out_proj(out.reshape(batch, 1, self.d_inner))

    def forward(self, hidden, attn_mask=None, state=None):
        batch, seq_len, _ = hidden.shape
        state = Mamba3State() if state is None else state
        if state.ssm_state is None:
            state.reset(batch, self.nheads, self.rank, self.headdim, self.d_state, self.num_rope_angles, hidden.device)
        outputs = [self._step(hidden[:, index], state) for index in range(seq_len)]
        return torch.cat(outputs, dim=1)
