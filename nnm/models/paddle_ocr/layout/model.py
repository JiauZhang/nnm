import torch
from torch import nn

from nnm.layers.mlp import MLPStack
from nnm.pretrained import PretrainedModel

from nnm.models.hgnet import HGNetV2
from nnm.models.rtdetr.encoder import HybridEncoder
from .decoder import LayoutDecoder
from nnm.layers.vision.position import GridSinePosition

from .hybrid import LayoutWarpHead


def conv_norm(channels, out_channels, kernel_size=1, stride=1, padding=0):
    return nn.Sequential(
        nn.Conv2d(channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
        nn.BatchNorm2d(out_channels),
    )


def gather_queries(tensor, topk):
    return tensor.gather(1, topk.unsqueeze(-1).expand(-1, -1, tensor.shape[-1]))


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
        half = grid_size * (2.0**level) / 2.0
        corners = torch.tensor(
            [0.5 - half, 0.5 - half, 0.5 + half, 0.5 - half, 0.5 + half, 0.5 + half, 0.5 - half, 0.5 + half],
            device=device,
            dtype=dtype,
        ).expand(1, height * width, 8)
        anchors.append(torch.cat([centers.reshape(1, height * width, 2), corners], -1))
    anchors = torch.cat(anchors, 1)
    valid = ((anchors > 1e-2) * (anchors < 1 - 1e-2)).all(-1, keepdim=True)
    anchors = torch.log(anchors / (1 - anchors))
    return torch.where(valid, anchors, torch.full((), torch.finfo(dtype).max, dtype=dtype, device=device)), valid


class PPDocLayoutV4(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.backbone = HGNetV2(config.backbone_config)
        backbone_channels = self.backbone.out_channels
        self.encoder_input_proj = nn.ModuleList(conv_norm(channels, hidden) for channels in backbone_channels)
        self.encoder = HybridEncoder(config, backbone_channels, GridSinePosition(config.encoder_hidden_dim))
        self.deform_head = LayoutWarpHead(config) if config.deform_pred else None
        self.enc_output = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden, eps=config.layer_norm_eps))
        self.enc_score_head = nn.Linear(hidden, config.num_labels)
        self.enc_bbox_head = MLPStack(hidden, hidden, config.num_coords, num_layers=3)
        self.decoder_input_proj = nn.ModuleList(conv_norm(hidden, hidden) for _ in backbone_channels)
        for _ in range(config.num_feature_levels - len(backbone_channels)):
            self.decoder_input_proj.append(conv_norm(hidden, hidden, 3, stride=2, padding=1))
        self.decoder = LayoutDecoder(config)
        self.denoising_class_embed = nn.Embedding(config.num_labels, hidden) if config.num_denoising > 0 else None

    def forward(self, pixel_values):
        features = self.backbone(pixel_values)
        encoded = self.encoder([conv(feature) for conv, feature in zip(self.encoder_input_proj, features)])
        sources = [conv(feature) for conv, feature in zip(self.decoder_input_proj, encoded)]
        spatial_shapes = torch.tensor([source.shape[-2:] for source in sources], device=pixel_values.device, dtype=torch.long)
        source_flat = torch.cat([source.flatten(2).transpose(1, 2) for source in sources], dim=1)
        anchors, valid_mask = build_anchors(spatial_shapes, pixel_values.device, source_flat.dtype)
        output_memory = self.enc_output(valid_mask.to(source_flat.dtype) * source_flat)
        enc_class = self.enc_score_head(output_memory)
        enc_coord = self.enc_bbox_head(output_memory) + anchors
        _, topk = enc_class.max(-1).values.topk(self.config.num_queries, dim=1)
        reference = gather_queries(enc_coord, topk).detach()
        decoder_output = self.decoder(gather_queries(output_memory, topk).detach(), source_flat, reference, spatial_shapes)
        warp = None
        if self.deform_head is not None:
            warp = self.deform_head(encoded[self.config.deform_level].detach())
        return {
            "warp_params": warp,
            **decoder_output,
            "enc_topk_logits": gather_queries(enc_class, topk),
            "enc_topk_bboxes": reference.sigmoid(),
        }
