import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.attention import SelfAttention
from nnm.layers.mlp import MLP, MLPStack
from nnm.layers.vision.attention import MultiScaleDeformableAttention
from nnm.layers.vision.position import inverse_sigmoid

from .order import RelativeOrderHead, SuccessorOrderHead


def quad_offsets_to_rect(quad):
    center = quad[..., :2]
    offset_x = quad[..., 2::2] - 0.5
    offset_y = quad[..., 3::2] - 0.5
    width = offset_x.amax(-1, keepdim=True) - offset_x.amin(-1, keepdim=True)
    height = offset_y.amax(-1, keepdim=True) - offset_y.amin(-1, keepdim=True)
    return torch.cat([center, width, height], dim=-1)


class LayoutDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.dropout = config.dropout
        self.self_attn = SelfAttention(hidden, config.decoder_attention_heads, qkv_bias=True, o_bias=True, causal=False)
        self.self_attn_layer_norm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)
        self.encoder_attn = MultiScaleDeformableAttention(
            hidden, config.decoder_attention_heads, config.num_feature_levels, config.decoder_n_points
        )
        self.encoder_attn_layer_norm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)
        self.mlp = MLP(hidden, config.decoder_ffn_dim, activation=config.decoder_activation_function)
        self.final_layer_norm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)

    def forward(self, hidden, query_pos, reference_points, encoder_hidden, spatial_shapes):
        residual = hidden
        hidden = F.dropout(self.self_attn(hidden, qk_pos=query_pos), p=self.dropout, training=self.training)
        hidden = self.self_attn_layer_norm(residual + hidden)
        residual = hidden
        hidden = self.encoder_attn(hidden, encoder_hidden, query_pos, reference_points, spatial_shapes)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        hidden = self.encoder_attn_layer_norm(residual + hidden)
        residual = hidden
        return self.final_layer_norm(residual + self.mlp(hidden))


class LayoutDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.num_queries = config.num_queries
        self.layers = nn.ModuleList([LayoutDecoderLayer(config) for _ in range(config.decoder_layers)])
        self.query_pos_head = MLPStack(config.num_coords, 2 * hidden, hidden, num_layers=2)
        self.bbox_embed = nn.ModuleList(
            [MLPStack(hidden, hidden, config.num_coords, num_layers=3) for _ in range(config.decoder_layers)]
        )
        self.class_embed = nn.ModuleList([nn.Linear(hidden, config.num_labels) for _ in range(config.decoder_layers)])
        self.successor_order_head = SuccessorOrderHead(config)
        self.relative_order_head = RelativeOrderHead(config)

    def forward(self, hidden, encoder_hidden, reference_points, spatial_shapes):
        reference_points = reference_points.sigmoid()
        intermediates = []
        references = []
        for index, layer in enumerate(self.layers):
            hidden = layer(
                hidden,
                self.query_pos_head(reference_points),
                quad_offsets_to_rect(reference_points).unsqueeze(2),
                encoder_hidden,
                spatial_shapes,
            )
            reference_points = (self.bbox_embed[index](hidden) + inverse_sigmoid(reference_points)).sigmoid()
            intermediates.append(hidden)
            references.append(reference_points)
        valid = hidden[:, -self.num_queries :]
        successor = self.successor_order_head(valid)
        return {
            "hidden": torch.stack(intermediates, dim=1),
            "reference": torch.stack(references, dim=1),
            "logits": self.class_embed[-1](hidden),
            "relative_order": self.relative_order_head(valid, successor),
            "successor_order": successor,
        }
