import torch
from torch import nn
from torch.nn import functional as F

INV_SQRT_E = 0.6065306597126334


def wkv7_recurrent(r, w_log, k, v, kk, a, state):
    """RWKV-7 generalized delta rule.

    r, w_log, k, v, kk, a: [batch, seq_len, heads, head_dim]
    state: [batch, heads, head_dim, head_dim], carried across calls.
    """
    batch, seq_len, num_heads, head_dim = r.shape
    out = torch.empty(batch, seq_len, num_heads, head_dim, device=r.device, dtype=torch.float32)
    state = state.float()
    for index in range(seq_len):
        decay = torch.exp(w_log[:, index])[:, :, None, :]
        kk_t = kk[:, index]
        value_key = v[:, index][..., None] @ k[:, index][:, :, None, :]
        erase = (-kk_t)[..., None] @ (kk_t * a[:, index])[:, :, None, :]
        state = state * decay + state @ erase + value_key
        out[:, index] = (state @ r[:, index][..., None]).squeeze(-1)
    return out.to(r.dtype), state


class Rwkv7TimeShift(nn.Module):
    def forward(self, x, shift_state, keep=None):
        batch, seq_len, hidden = x.shape
        prev = torch.zeros_like(x[:, :1]) if shift_state is None else shift_state[:, None]
        shifted = torch.cat([prev, x[:, :-1]], dim=1)
        if keep is None:
            return shifted, x[:, -1]
        positions = torch.arange(seq_len, device=x.device)
        last = ((keep.squeeze(-1) > 0) * positions).argmax(dim=-1)
        return shifted, x[torch.arange(batch, device=x.device), last]


class Rwkv7TimeMix(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.state_dtype = getattr(torch, config.wkv_state_dtype)

        self.time_shift = Rwkv7TimeShift()
        self.x_r = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_w = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_k = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_v = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_a = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_g = nn.Parameter(torch.zeros(1, 1, self.hidden_size))

        self.w1 = nn.Parameter(torch.zeros(self.hidden_size, config.decay_low_rank_dim))
        self.w2 = nn.Parameter(torch.zeros(config.decay_low_rank_dim, self.hidden_size))
        self.w0 = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.a1 = nn.Parameter(torch.zeros(self.hidden_size, config.a_low_rank_dim))
        self.a2 = nn.Parameter(torch.zeros(config.a_low_rank_dim, self.hidden_size))
        self.a0 = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.g1 = nn.Parameter(torch.zeros(self.hidden_size, config.gate_low_rank_dim))
        self.g2 = nn.Parameter(torch.zeros(config.gate_low_rank_dim, self.hidden_size))
        if layer_idx == 0:
            self.register_buffer("v1", torch.zeros(self.hidden_size, config.v_low_rank_dim))
            self.register_buffer("v2", torch.zeros(config.v_low_rank_dim, self.hidden_size))
            self.register_buffer("v0", torch.zeros(1, 1, self.hidden_size))
        else:
            self.v1 = nn.Parameter(torch.zeros(self.hidden_size, config.v_low_rank_dim))
            self.v2 = nn.Parameter(torch.zeros(config.v_low_rank_dim, self.hidden_size))
            self.v0 = nn.Parameter(torch.zeros(1, 1, self.hidden_size))

        self.k_k = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.k_a = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.r_k = nn.Parameter(torch.zeros(self.num_heads, self.head_dim))

        self.receptance = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.key = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.value = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.output = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.ln_x = nn.GroupNorm(self.num_heads, self.hidden_size, eps=config.norm_eps * self.head_dim)

    def _gates(self, xw, xa, xg, xv):
        w_log = -INV_SQRT_E * torch.sigmoid(torch.tanh(xw @ self.w1) @ self.w2 + self.w0)
        a = torch.sigmoid((xa @ self.a1) @ self.a2 + self.a0)
        g = torch.sigmoid(xg @ self.g1) @ self.g2
        v_gate = None if xv is None else torch.sigmoid((xv @ self.v1) @ self.v2 + self.v0)
        return w_log, a, g, v_gate

    def forward(self, x, v_first=None, shift_state=None, wkv_state=None, keep=None):
        batch, seq_len, hidden = x.shape
        heads, head_dim = self.num_heads, self.head_dim

        shifted, shift_state = self.time_shift(x, shift_state, keep)
        delta = shifted - x
        xr = x + self.x_r * delta
        xw = x + self.x_w * delta
        xk = x + self.x_k * delta
        xv = x + self.x_v * delta
        xa = x + self.x_a * delta
        xg = x + self.x_g * delta

        r = self.receptance(xr)
        k = self.key(xk)
        v = self.value(xv)
        w_log, a, g, v_gate = self._gates(xw, xa, xg, None if self.layer_idx == 0 else xv)

        if keep is not None:
            w_log = w_log * keep
            k = k * keep
            v = v * keep

        if self.layer_idx == 0:
            v_first = v
        else:
            v = v + (v_first - v) * v_gate

        kk = F.normalize((k * self.k_k).view(batch, seq_len, heads, head_dim), dim=-1, p=2.0).view(batch, seq_len, hidden)
        if keep is not None:
            kk = torch.where(keep.bool().expand_as(kk), kk, torch.zeros_like(kk))
        k = k * (1 + (a - 1) * self.k_a)

        if wkv_state is None:
            wkv_state = torch.zeros(batch, heads, head_dim, head_dim, device=r.device, dtype=self.state_dtype)

        y, wkv_state = wkv7_recurrent(
            r.view(batch, seq_len, heads, head_dim),
            w_log.view(batch, seq_len, heads, head_dim),
            k.view(batch, seq_len, heads, head_dim),
            v.view(batch, seq_len, heads, head_dim),
            kk.view(batch, seq_len, heads, head_dim),
            a.view(batch, seq_len, heads, head_dim),
            wkv_state,
        )

        y = self.ln_x(y.reshape(batch * seq_len, hidden)).view(batch, seq_len, hidden)
        rh = r.view(batch, seq_len, heads, head_dim)
        kh = k.view(batch, seq_len, heads, head_dim)
        vh = v.view(batch, seq_len, heads, head_dim)
        bonus = ((rh * kh * self.r_k).sum(dim=-1, keepdim=True) * vh).reshape(batch, seq_len, hidden)
        y = self.output((y + bonus) * g)
        return y, v_first, shift_state, wkv_state


class Rwkv7ChannelMix(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.time_shift = Rwkv7TimeShift()
        self.x_k = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.key = nn.Linear(self.hidden_size, config.intermediate_size, bias=False)
        self.value = nn.Linear(config.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x, shift_state=None, keep=None):
        shifted, shift_state = self.time_shift(x, shift_state, keep)
        xk = x + self.x_k * (shifted - x)
        inner = F.relu(self.key(xk)) ** 2
        return self.value(inner), shift_state
