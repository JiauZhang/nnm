import torch.nn.functional as F
from torch import nn

from nnm.layers.attention import SelfAttention
from nnm.pretrained import PretrainedModel


class Wav2Vec2FeatureExtractor(nn.Module):
    def __init__(self, conv_dim, conv_kernel, conv_stride, conv_bias=False):
        super().__init__()
        self.conv_layers = nn.ModuleList()
        in_channels = 1
        for dim, kernel, stride in zip(conv_dim, conv_kernel, conv_stride):
            self.conv_layers.append(
                nn.ModuleDict(
                    {
                        "conv": nn.Conv1d(in_channels, dim, kernel, stride=stride, bias=conv_bias),
                        "layer_norm": nn.GroupNorm(dim // 16, dim) if dim >= 32 else nn.GroupNorm(1, dim),
                    }
                )
            )
            in_channels = dim

    def forward(self, hidden):
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(1)
        for layer in self.conv_layers:
            hidden = layer["layer_norm"](F.gelu(layer["conv"](hidden)))
        return hidden


class Wav2Vec2EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.attention = SelfAttention(hidden, config.num_attention_heads, qkv_bias=True, o_bias=True, causal=False)
        self.layer_norm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden, config.intermediate_size),
            nn.GELU(),
            nn.Linear(config.intermediate_size, hidden),
        )
        self.final_layer_norm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)

    def forward(self, hidden):
        hidden = self.layer_norm(hidden + self.attention(hidden))
        return self.final_layer_norm(hidden + self.feed_forward(hidden))


class Wav2Vec2(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.conv_dim = config.conv_dim
        self.feature_extractor = Wav2Vec2FeatureExtractor(
            config.conv_dim, config.conv_kernel, config.conv_stride, config.conv_bias
        )
        self.feature_projection = nn.ModuleDict(
            {
                "layer_norm": nn.LayerNorm(config.conv_dim[-1], eps=config.layer_norm_eps),
                "projection": nn.Linear(config.conv_dim[-1], config.hidden_size),
            }
        )
        self.encoder = nn.ModuleDict(
            {
                "pos_conv_embed": nn.ModuleDict(
                    {
                        "conv": nn.Conv1d(
                            config.hidden_size,
                            config.hidden_size,
                            config.num_conv_pos_embeddings,
                            padding=config.num_conv_pos_embeddings // 2,
                            groups=config.num_conv_pos_embedding_groups,
                        )
                    }
                ),
                "layer_norm": nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
                "layers": nn.ModuleList([Wav2Vec2EncoderLayer(config) for _ in range(config.num_hidden_layers)]),
            }
        )

    def load_weights(self, reader, config):
        for key, tensor in reader.tensors():
            target = key.replace(".attention.out_proj.", ".attention.o_proj.")
            if self.has_weight(target):
                self.set_weight(target, tensor)
            else:
                self._unexpected_keys.add(key)

    def forward(self, input_values):
        hidden = self.feature_extractor(input_values)
        hidden = hidden.transpose(1, 2)
        hidden = self.feature_projection["projection"](self.feature_projection["layer_norm"](hidden))
        hidden = hidden.transpose(1, 2)
        position = self.encoder["pos_conv_embed"]["conv"](hidden)
        hidden = hidden + F.gelu(position)[..., : hidden.shape[-1]]
        hidden = hidden.transpose(1, 2)
        for layer in self.encoder["layers"]:
            hidden = layer(hidden)
        return self.encoder["layer_norm"](hidden)
