import torch
from torch import nn
from torch.nn import functional as F


def l2norm(x, dim=-1):
    return x / x.norm(p=2, dim=dim, keepdim=True).clamp_min(1e-6)


def delta_step(state, k, v, beta, decay=None, erase=None):
    key = k if erase is None else k * erase
    if decay is not None:
        state = state * decay[..., None]
    prediction = torch.einsum("bhkd,bhk->bhd", state, k)
    state = state + key[..., :, None] * ((v - prediction) * beta)[..., None, :]
    return state


def delta_read(state, q):
    return torch.einsum("bhkd,bhk->bhd", state, q)


def delta_recurrent(q, k, v, beta, decay=None, erase=None, state=None):
    batch, seq_len, heads, head_dim = k.shape
    value_dim = v.shape[-1]
    if state is None:
        state = torch.zeros(batch, heads, head_dim, value_dim, dtype=torch.float32, device=k.device)
    out = torch.empty(batch, seq_len, heads, value_dim, dtype=torch.float32, device=k.device)
    for index in range(seq_len):
        step_beta = beta[:, index].float()
        step_beta = step_beta[..., None] if step_beta.dim() == 2 else step_beta
        step_decay = None if decay is None else decay[:, index].float()
        if step_decay is not None and step_decay.dim() == 2:
            step_decay = step_decay[..., None]
        state = delta_step(
            state,
            k[:, index].float(),
            v[:, index].float(),
            step_beta,
            decay=step_decay,
            erase=None if erase is None else erase[:, index].float(),
        )
        out[:, index] = delta_read(state, q[:, index].float())
    return out, state


def delta_chunked(q, k, v, beta, decay=None, erase=None, chunk_size=64, state=None):
    if decay is not None and decay.dim() == 4:
        return delta_recurrent(q, k, v, beta, decay, erase, state=state)

    batch, seq_len, heads, head_dim = k.shape
    value_dim = v.shape[-1]
    vector_write = beta.dim() == 4
    dtype = torch.float32
    if state is None:
        state = torch.zeros(batch, heads, head_dim, value_dim, dtype=dtype, device=k.device)
    out = torch.zeros(batch, seq_len, heads, value_dim, dtype=dtype, device=k.device)
    eye = torch.eye(chunk_size, dtype=dtype, device=k.device)

    for start in range(0, seq_len, chunk_size):
        stop = min(start + chunk_size, seq_len)
        length = stop - start
        qc = q[:, start:stop].float().transpose(1, 2)
        kc = k[:, start:stop].float().transpose(1, 2)
        vc = v[:, start:stop].float().transpose(1, 2)
        bc = beta[:, start:stop].float().transpose(1, 2)
        keys = kc if erase is None else kc * erase[:, start:stop].float().transpose(1, 2)
        if decay is None:
            log_gamma = torch.zeros(batch, heads, length, dtype=dtype, device=k.device)
        else:
            log_gamma = decay[:, start:stop].float().transpose(1, 2).clamp_min(1e-30).log().cumsum(dim=2)
        gamma = log_gamma.exp()
        relative = (log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)).exp()

        lower = torch.tril((kc @ keys.transpose(-1, -2)) * relative, diagonal=-1)
        read = torch.tril((qc @ keys.transpose(-1, -2)) * relative)
        prediction = gamma.unsqueeze(-1) * (kc @ state)
        if vector_write:
            identity = eye[:length, :length][None, None, :, :, None]
            column_beta = bc[..., :, None, :]
            system = identity + lower[..., None] * column_beta
            rhs = (bc * (vc - prediction)).transpose(-1, -2).unsqueeze(-1)
            writes = (
                torch.linalg.solve_triangular(system.permute(0, 1, 4, 2, 3), rhs, upper=False, unitriangular=True)
                .squeeze(-1)
                .transpose(-1, -2)
            )
        else:
            weights = lower * bc[..., :, None]
            residual = bc[..., None] * (vc - prediction)
            writes = torch.linalg.solve_triangular(eye[:length, :length] + weights, residual, upper=False, unitriangular=True)
        out[:, start:stop] = (gamma.unsqueeze(-1) * (qc @ state) + read @ writes).transpose(1, 2)
        tail = (log_gamma[:, :, -1:] - log_gamma).exp().unsqueeze(-1)
        state = gamma[:, :, -1:].unsqueeze(-1) * state + (kc * tail).transpose(-1, -2) @ writes
    return out, state


class DeltaNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.conv_size = config.conv_size
        self.chunk_size = getattr(config, "delta_chunk_size", 64)
        self.qkv = nn.Linear(self.hidden_size, 3 * self.num_heads * self.head_dim, bias=False)
        self.beta_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.conv1d = nn.Conv1d(
            3 * self.num_heads * self.head_dim,
            3 * self.num_heads * self.head_dim,
            kernel_size=self.conv_size,
            groups=3 * self.num_heads * self.head_dim,
            padding=self.conv_size - 1,
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def _prepare(self, hidden, conv_state):
        batch, seq_len, _ = hidden.shape
        mixed, conv_state = self._conv(hidden, conv_state)
        q, k, v = mixed.split(self.num_heads * self.head_dim, dim=-1)
        q = l2norm(q.view(batch, seq_len, self.num_heads, self.head_dim))
        k = l2norm(k.view(batch, seq_len, self.num_heads, self.head_dim))
        v = v.view(batch, seq_len, self.num_heads, self.head_dim)
        return q, k, v, conv_state

    def _apply(self, q, k, v, beta, decay, erase, recurrent_state):
        if q.shape[1] > 1:
            return delta_chunked(q, k, v, beta, decay, erase, chunk_size=self.chunk_size, state=recurrent_state)
        return delta_recurrent(q, k, v, beta, decay, erase, state=recurrent_state)

    def forward(self, hidden, conv_state=None, recurrent_state=None):
        batch, seq_len, _ = hidden.shape
        q, k, v, conv_state = self._prepare(hidden, conv_state)
        beta = torch.sigmoid(self.beta_proj(hidden))
        out, state = self._apply(q, k, v, beta, None, None, recurrent_state)
        return self.o_proj(out.to(hidden.dtype).reshape(batch, seq_len, -1)), conv_state, state

    def _conv(self, hidden, conv_state):
        window_size = self.conv_size - 1
        channels = 3 * self.num_heads * self.head_dim
        projected = self.qkv(hidden).transpose(1, 2)
        if conv_state is not None:
            window = torch.cat([conv_state, projected], dim=-1)
            convolved = F.conv1d(window, self.conv1d.weight, self.conv1d.bias, groups=channels)
            new_state = window[..., -window_size:]
        else:
            convolved = F.conv1d(projected, self.conv1d.weight, self.conv1d.bias, padding=window_size, groups=channels)[
                ..., : projected.shape[-1]
            ]
            new_state = projected[..., -window_size:]
            if new_state.shape[-1] < window_size:
                new_state = F.pad(new_state, (window_size - new_state.shape[-1], 0))
        return F.silu(convolved).transpose(1, 2), new_state


class GatedDeltaNet(DeltaNet):
    def __init__(self, config):
        super().__init__(config)
        self.a_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(self.num_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_heads))

    def forward(self, hidden, conv_state=None, recurrent_state=None):
        batch, seq_len, _ = hidden.shape
        q, k, v, conv_state = self._prepare(hidden, conv_state)
        beta = torch.sigmoid(self.beta_proj(hidden))
        a = self.a_proj(hidden)
        decay = torch.exp(-torch.exp(self.A_log.float()) * F.softplus(a.float() + self.dt_bias))
        out, state = self._apply(q, k, v, beta, decay, None, recurrent_state)
        return self.o_proj(out.to(hidden.dtype).reshape(batch, seq_len, -1)), conv_state, state


class KimiDeltaAttention(DeltaNet):
    def __init__(self, config):
        super().__init__(config)
        self.f_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(self.num_heads * self.head_dim))
        self.A_log = nn.Parameter(torch.zeros(self.num_heads * self.head_dim))

    def forward(self, hidden, conv_state=None, recurrent_state=None):
        batch, seq_len, _ = hidden.shape
        q, k, v, conv_state = self._prepare(hidden, conv_state)
        beta = torch.sigmoid(self.beta_proj(hidden))
        forget = self.f_proj(hidden).view(batch, seq_len, self.num_heads, self.head_dim)
        log_decay = -torch.exp(self.A_log.float()).view(self.num_heads, self.head_dim)
        decay = torch.exp(log_decay * F.softplus(forget.float() + self.dt_bias.view(self.num_heads, self.head_dim)))
        out, state = self._apply(q, k, v, beta, decay, None, recurrent_state)
        return self.o_proj(out.to(hidden.dtype).reshape(batch, seq_len, -1)), conv_state, state


class GatedDeltaNet2(DeltaNet):
    def __init__(self, config):
        super().__init__(config)
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.w_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.f_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(self.num_heads * self.head_dim))
        self.A_log = nn.Parameter(torch.zeros(self.num_heads * self.head_dim))

    def forward(self, hidden, conv_state=None, recurrent_state=None):
        batch, seq_len, _ = hidden.shape
        q, k, v, conv_state = self._prepare(hidden, conv_state)
        erase = torch.sigmoid(self.b_proj(hidden).view(batch, seq_len, self.num_heads, self.head_dim))
        write = torch.sigmoid(self.w_proj(hidden).view(batch, seq_len, self.num_heads, self.head_dim))
        forget = self.f_proj(hidden).view(batch, seq_len, self.num_heads, self.head_dim)
        log_decay = -torch.exp(self.A_log.float()).view(self.num_heads, self.head_dim)
        decay = torch.exp(log_decay * F.softplus(forget.float() + self.dt_bias.view(self.num_heads, self.head_dim)))
        out, state = self._apply(q, k, v, write, decay, erase, recurrent_state)
        return self.o_proj(out.to(hidden.dtype).reshape(batch, seq_len, -1)), conv_state, state
