import re

import torch
from torch import nn

from nnm.layers.conv import ConvNormAct
from nnm.layers.mlp import MLPStack
from nnm.layers.sinusoidal import sinusoidal_embedding
from nnm.models.hgnet import HGNetV2
from nnm.models.presnet import PResNet
from nnm.pretrained import PretrainedModel

from .decoder import Decoder
from .denoising import build_denoising_queries
from .encoder import HybridEncoder


class RTDetrSinePosition(nn.Module):
    def __init__(self, embedding_dim, temperature=10000.0):
        super().__init__()
        self.pos_dim = embedding_dim // 4
        self.temperature = temperature

    def forward(self, hidden, height, width):
        device = hidden.device
        grid_h = torch.arange(height, device=device, dtype=torch.float32)
        grid_w = torch.arange(width, device=device, dtype=torch.float32)
        grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")
        emb_h = sinusoidal_embedding(grid_h.flatten(), 2 * self.pos_dim, self.temperature, denominator=self.pos_dim)
        emb_w = sinusoidal_embedding(grid_w.flatten(), 2 * self.pos_dim, self.temperature, denominator=self.pos_dim)
        return torch.cat([emb_h, emb_w], dim=1).unsqueeze(0).to(hidden.dtype)


def build_anchors(spatial_shapes, device, dtype, grid_size=0.05):
    anchors = []
    for level, (height, width) in enumerate(spatial_shapes.tolist()):
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype),
            indexing="ij",
        )
        centers = torch.stack([grid_x, grid_y], -1).unsqueeze(0) + 0.5
        centers[..., 0] /= width
        centers[..., 1] /= height
        sizes = torch.full_like(centers, grid_size * (2.0**level))
        anchors.append(torch.cat([centers, sizes], -1).reshape(1, height * width, 4))
    anchors = torch.cat(anchors, 1)
    valid = ((anchors > 1e-2) * (anchors < 1 - 1e-2)).all(-1, keepdim=True)
    return torch.log(anchors / (1 - anchors)), valid


def gather_queries(tensor, index):
    return tensor.gather(1, index.unsqueeze(-1).expand(-1, -1, tensor.shape[-1]))


STEM_CONV = re.compile(r"^backbone\.stem\.(\d+)\.convolution\.(.*)$")
STEM_NORM = re.compile(r"^backbone\.stem\.(\d+)\.normalization\.(.*)$")
STAGE_LAYER = re.compile(r"^backbone\.stages\.(\d+)\.layers\.(\d+)\.layer\.(\d+)\.(convolution|normalization)\.(.*)$")
STAGE_SHORTCUT = re.compile(
    r"^backbone\.stages\.(\d+)\.layers\.(\d+)\.shortcut\.(?:(\d+)\.)?(convolution|normalization)\.(.*)$"
)
PROJ = re.compile(r"^(encoder|decoder)_input_proj\.(\d+)\.([01])\.(.*)$")
BOTTLENECK = re.compile(r"^(encoder\.(?:fpn_blocks|pan_blocks)\.\d+\.bottlenecks\.\d+)\.conv([12])\.")
CSP_BLOCK = re.compile(r"^(encoder\.(?:fpn_blocks|pan_blocks)\.\d+)\.conv([123])\.")
CSP_NAMES = {"1": "input_conv", "2": "shortcut_conv", "3": "output_conv"}


def _rename(key):
    key = key.replace("backbone.model.embedder.embedder.", "backbone.stem.")
    key = key.replace("backbone.model.encoder.stages.", "backbone.stages.")
    key = key.replace("encoder.encoder.", "encoder.aifi.")
    key = key.replace(".out_proj.", ".o_proj.")
    if ".mlp." not in key:
        key = key.replace(".fc1.", ".mlp.fc1.").replace(".fc2.", ".mlp.fc2.")
    match = STEM_CONV.match(key)
    if match:
        return f"backbone.stem.{match.group(1)}.conv.{match.group(2)}"
    match = STEM_NORM.match(key)
    if match:
        return f"backbone.stem.{match.group(1)}.bn.{match.group(2)}"
    match = STAGE_LAYER.match(key)
    if match:
        stage, block, index, kind, rest = match.groups()
        leaf = "conv" if kind == "convolution" else "bn"
        return f"backbone.stages.{stage}.{block}.conv{int(index) + 1}.{leaf}.{rest}"
    match = STAGE_SHORTCUT.match(key)
    if match:
        stage, block, index, kind, rest = match.groups()
        leaf = "conv" if kind == "convolution" else "bn"
        prefix = f"backbone.stages.{stage}.{block}.shortcut"
        return f"{prefix}.{index}.{leaf}.{rest}" if index else f"{prefix}.{leaf}.{rest}"
    if key.startswith("backbone."):
        return key
    match = PROJ.match(key)
    if match:
        side, level, index, rest = match.groups()
        leaf = "conv" if index == "0" else "bn"
        return f"{side}_input_proj.{level}.{leaf}.{rest}"
    key = BOTTLENECK.sub(lambda m: f"{m.group(1)}.{'spatial_conv' if m.group(2) == '1' else 'channel_conv'}.", key)
    key = CSP_BLOCK.sub(lambda m: f"{m.group(1)}.{CSP_NAMES[m.group(2)]}.", key)
    return key.replace(".norm.", ".bn.")


class RTDetr(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        if config.backbone_config.model_type == "hgnet_v2":
            self.backbone = HGNetV2(config.backbone_config)
        else:
            self.backbone = PResNet(config.backbone_config)
        channels = self.backbone.out_channels
        self.encoder_input_proj = nn.ModuleList(
            ConvNormAct(ch, config.encoder_hidden_dim, 1, padding=0, activation=None) for ch in channels
        )
        self.encoder = HybridEncoder(
            config, channels, RTDetrSinePosition(config.encoder_hidden_dim, config.positional_encoding_temperature)
        )
        self.decoder_input_proj = nn.ModuleList(
            ConvNormAct(config.encoder_hidden_dim, hidden, 1, padding=0, activation=None) for _ in channels
        )
        for _ in range(config.num_feature_levels - len(channels)):
            self.decoder_input_proj.append(ConvNormAct(hidden, hidden, 3, stride=2, padding=1, activation=None))
        self.enc_output = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden, eps=config.layer_norm_eps))
        self.enc_score_head = nn.Linear(hidden, config.num_labels)
        self.enc_bbox_head = MLPStack(hidden, hidden, 4, num_layers=3)
        self.denoising_class_embed = nn.Embedding(config.num_labels + 1, hidden) if config.num_denoising > 0 else None
        self.decoder = Decoder(config)
        self._init_weights()

    def _init_weights(self):
        for module in [self.enc_score_head, *self.enc_bbox_head.layers]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0)
        if self.denoising_class_embed is not None:
            nn.init.normal_(self.denoising_class_embed.weight)

    def load_weights(self, reader, config):
        state_keys = set(self.state_dict())
        for key, tensor in reader.tensors():
            if key in state_keys:
                self.set_weight(key, tensor)
                continue
            if not key.startswith("model."):
                continue
            target = _rename(key[len("model.") :])
            if target in state_keys:
                self.set_weight(target, tensor)

    def forward(self, pixel_values, targets=None):
        features = self.backbone(pixel_values)
        projected = [conv(feature) for conv, feature in zip(self.encoder_input_proj, features)]
        encoded = self.encoder(projected)
        sources = [conv(feature) for conv, feature in zip(self.decoder_input_proj, encoded)]
        spatial_shapes = torch.tensor([source.shape[-2:] for source in sources], device=pixel_values.device)
        source_flat = torch.cat([source.flatten(2).transpose(1, 2) for source in sources], dim=1)
        anchors, valid_mask = build_anchors(spatial_shapes, pixel_values.device, source_flat.dtype)
        anchors = torch.where(valid_mask, anchors, torch.inf)
        memory = self.enc_output(valid_mask.to(source_flat.dtype) * source_flat)
        enc_class = self.enc_score_head(memory)
        enc_coord = self.enc_bbox_head(memory) + anchors
        _, topk = enc_class.max(-1).values.topk(self.config.num_queries, dim=1)
        reference = gather_queries(enc_coord, topk).detach()
        queries = gather_queries(memory, topk).detach()
        denoising = None
        if self.training and self.denoising_class_embed is not None and targets is not None:
            denoising = build_denoising_queries(
                targets,
                self.config.num_labels,
                self.config.num_denoising,
                self.config.label_noise_ratio,
                self.config.box_noise_scale,
                self.denoising_class_embed,
                pixel_values.device,
            )
            if denoising is not None:
                queries = torch.cat([denoising["queries"], queries], dim=1)
                reference = torch.cat([denoising["reference"], reference], dim=1)
        output = self.decoder(queries, source_flat, reference, spatial_shapes)
        return {
            "logits": output["logits"],
            "boxes": output["boxes"],
            "hidden": output["hidden"],
            "enc_logits": enc_class,
            "enc_boxes": enc_coord.sigmoid(),
            "enc_topk_logits": gather_queries(enc_class, topk),
            "enc_topk_boxes": reference.sigmoid(),
            "denoising": denoising,
        }
