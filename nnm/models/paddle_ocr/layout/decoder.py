import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.attention import SelfAttention
from nnm.layers.mlp import MLP
from nnm.models.detr import DetrMLP, inverse_sigmoid

from .order import RelativeOrderHead, SuccessorOrderHead


def multi_scale_deformable_attention(value, spatial_shapes, sampling_locations, attention_weights):
    batch_size, _, num_heads, hidden_dim = value.shape
    _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape
    value_list = value.split([height * width for height, width in spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampling_values = []
    for level, (height, width) in enumerate(spatial_shapes):
        value_level = value_list[level].flatten(2).transpose(1, 2).reshape(batch_size * num_heads, hidden_dim, height, width)
        grid_level = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampling_values.append(
            F.grid_sample(value_level, grid_level, mode="bilinear", padding_mode="zeros", align_corners=False)
        )
    weights = attention_weights.transpose(1, 2).reshape(batch_size * num_heads, 1, num_queries, num_levels * num_points)
    output = (torch.stack(sampling_values, dim=-2).flatten(-2) * weights).sum(-1)
    return output.view(batch_size, num_heads * hidden_dim, num_queries).transpose(1, 2).contiguous()


class MSDeformableAttention(nn.Module):
    def __init__(self, config, num_points):
        super().__init__()
        hidden = config.hidden_size
        self.hidden_size = hidden
        self.num_heads = config.decoder_attention_heads
        self.num_levels = config.num_feature_levels
        self.num_points = num_points
        self.sampling_offsets = nn.Linear(hidden, self.num_heads * self.num_levels * num_points * 2)
        self.attention_weights = nn.Linear(hidden, self.num_heads * self.num_levels * num_points)
        self.value_proj = nn.Linear(hidden, hidden)
        self.output_proj = nn.Linear(hidden, hidden)

    def forward(self, hidden, encoder_hidden, query_pos, reference_points, spatial_shapes):
        hidden = hidden + query_pos
        batch_size, num_queries, _ = hidden.shape
        head_dim = self.hidden_size // self.num_heads
        value = self.value_proj(encoder_hidden).view(batch_size, -1, self.num_heads, head_dim)
        offsets = self.sampling_offsets(hidden).view(
            batch_size, num_queries, self.num_heads, self.num_levels, self.num_points, 2
        )
        weights = self.attention_weights(hidden).view(
            batch_size, num_queries, self.num_heads, self.num_levels * self.num_points
        )
        weights = weights.softmax(dim=-1).view(batch_size, num_queries, self.num_heads, self.num_levels, self.num_points)
        locations = (
            reference_points[:, :, None, :, None, :2]
            + offsets / self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5
        )
        output = multi_scale_deformable_attention(value, spatial_shapes, locations, weights)
        return self.output_proj(output)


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
        self.encoder_attn = MSDeformableAttention(config, config.decoder_n_points)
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
        self.query_pos_head = DetrMLP(config.num_coords, 2 * hidden, hidden, num_layers=2)
        self.bbox_embed = nn.ModuleList(
            [DetrMLP(hidden, hidden, config.num_coords, num_layers=3) for _ in range(config.decoder_layers)]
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
