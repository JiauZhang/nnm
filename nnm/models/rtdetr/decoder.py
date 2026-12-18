import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.attention import SelfAttention
from nnm.layers.mlp import MLP, MLPStack
from nnm.layers.vision.attention import MultiScaleDeformableAttention
from nnm.layers.vision.position import inverse_sigmoid


class DecoderLayer(nn.Module):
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


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.num_queries = config.num_queries
        self.num_coords = 4
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.decoder_layers)])
        self.query_pos_head = MLPStack(self.num_coords, 2 * hidden, hidden, num_layers=2)
        self.bbox_embed = nn.ModuleList(
            [MLPStack(hidden, hidden, self.num_coords, num_layers=3) for _ in range(config.decoder_layers)]
        )
        self.class_embed = nn.ModuleList([nn.Linear(hidden, config.num_labels) for _ in range(config.decoder_layers)])

    def forward(self, hidden, encoder_hidden, reference_points, spatial_shapes):
        reference_points = reference_points.sigmoid()
        hiddens = []
        logits = []
        boxes = []
        for index, layer in enumerate(self.layers):
            hidden = layer(
                hidden,
                self.query_pos_head(reference_points),
                reference_points.unsqueeze(2),
                encoder_hidden,
                spatial_shapes,
            )
            reference_points = (self.bbox_embed[index](hidden) + inverse_sigmoid(reference_points)).sigmoid()
            hiddens.append(hidden)
            boxes.append(reference_points)
            logits.append(self.class_embed[index](hidden))
        return {
            "hidden": torch.stack(hiddens, dim=1),
            "logits": torch.stack(logits, dim=1),
            "boxes": torch.stack(boxes, dim=1),
        }
