import torch
from torch import nn


class GlobalPointerHead(nn.Module):
    def __init__(self, config, antisymmetric):
        super().__init__()
        self.head_size = config.global_pointer_head_size
        self.scaling = self.head_size**-0.5
        self.antisymmetric = antisymmetric
        self.q_proj = nn.Linear(config.hidden_size, self.head_size)
        self.k_proj = nn.Linear(config.hidden_size, self.head_size)
        self.dropout = nn.Dropout(config.gp_dropout_value)
        self.register_buffer("eye", torch.eye(config.num_queries), persistent=False)

    def forward(self, hidden):
        queries = self.dropout(self.q_proj(hidden))
        keys = self.dropout(self.k_proj(hidden))
        logits = (queries @ keys.transpose(-2, -1)) * self.scaling
        if self.antisymmetric:
            return logits - logits.transpose(-2, -1)
        return logits - self.eye * 1e4


class OrderClosureFusion(nn.Module):
    """Folds a damped transitive closure of the successor graph into the relative order logits."""

    def __init__(self, config):
        super().__init__()
        self.steps = config.s2r_steps
        self.damping = config.s2r_damping
        self.closure_weight = nn.Parameter(torch.full((1,), config.s2r_closure_weight_init))
        self.register_buffer("one_minus_eye", 1.0 - torch.eye(config.num_queries), persistent=False)

    def forward(self, relative_logits, successor_logits):
        adjacency = successor_logits.sigmoid() * self.one_minus_eye.to(successor_logits.dtype)
        adjacency = adjacency / adjacency.sum(-1, keepdim=True).clamp(min=1.0)
        closure = adjacency
        power = adjacency
        for _ in range(self.steps - 1):
            power = self.damping * torch.bmm(adjacency, power)
            closure = closure + power
        return self.closure_weight * (closure - closure.transpose(-2, -1)) + relative_logits


class LayoutOrderHead(nn.Module):
    """Reading-order scorer. Only the last projection scores; earlier ones are the per-layer auxiliary
    projections kept by the released checkpoint."""

    def __init__(self, config, antisymmetric):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(config.hidden_size, config.hidden_size) for _ in range(config.decoder_layers)])
        self.global_pointer = GlobalPointerHead(config, antisymmetric)

    def score(self, hidden):
        return self.global_pointer(self.proj[-1](hidden))


class SuccessorOrderHead(LayoutOrderHead):
    def __init__(self, config):
        super().__init__(config, antisymmetric=False)

    def forward(self, hidden):
        return self.score(hidden)


class RelativeOrderHead(LayoutOrderHead):
    def __init__(self, config):
        super().__init__(config, antisymmetric=True)
        self.closure = OrderClosureFusion(config)

    def forward(self, hidden, successor_logits):
        return self.closure(self.score(hidden), successor_logits)
