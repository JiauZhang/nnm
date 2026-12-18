import itertools
import re

import torch
from conippets.config import Config

from nnm.models.qwen4.language import Qwen4LM, Qwen4MTP
from nnm.models.qwen4.vision import Qwen4VisionModel
from nnm.pretrained import FP8_DTYPES, PretrainedModel, dequant_block_fp8

SHARD = re.compile(r"^(.*ngram_embedding)\.shard_(\d+)\.weight$")


def vision_position_ids(start, grid_thw, spatial_merge_size, temporal_merge_size=1):
    grid_t = int(grid_thw[0]) // temporal_merge_size
    grid_h = int(grid_thw[1]) // spatial_merge_size
    grid_w = int(grid_thw[2]) // spatial_merge_size
    temporal = torch.arange(grid_t)
    height = torch.arange(grid_h) + start
    width = torch.arange(grid_w) + start
    temporal, height, width = torch.meshgrid(temporal, height, width, indexing="ij")
    positions = torch.stack([temporal, height, width], dim=0).reshape(3, -1)
    positions[0] += start
    return positions


def rope_index(input_ids, token_types, grids, spatial_merge_size):
    batch, length = input_ids.shape
    position_ids = torch.zeros(3, batch, length, dtype=input_ids.dtype)
    grids = iter(grids.tolist()) if grids is not None else None
    for index in range(batch):
        current = 0
        pieces = []
        for token_type, group in itertools.groupby(token_types[index].tolist()):
            span = list(group)
            if token_type == 0:
                pieces.append(torch.arange(len(span)).view(1, -1).expand(3, -1) + current)
                current += len(span)
            else:
                positions = vision_position_ids(current, next(grids), spatial_merge_size)
                pieces.append(positions)
                current = int(positions.max()) + 1
        position_ids[:, index] = torch.cat(pieces, dim=1)
    return position_ids


def _upstream_key(key):
    if key.startswith("model.language_model."):
        return "lm.model." + key[len("model.language_model.") :]
    if key.startswith("model.visual."):
        return "visual." + key[len("model.visual.") :]
    if key.startswith("lm_head."):
        return "lm.lm_head." + key[len("lm_head.") :]
    return key


class Qwen4VLM(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        text_config = Config(**config.text_config) if isinstance(config.text_config, dict) else config.text_config
        vision_config = Config(**config.vision_config) if isinstance(config.vision_config, dict) else config.vision_config
        self.config = config
        self.lm = Qwen4LM(text_config)
        self.visual = Qwen4VisionModel(vision_config)
        self.mtp = Qwen4MTP(text_config) if text_config.get("mtp_num_hidden_layers", 0) else None

    def forward(self, input_ids, pixel_values=None, grid_thw=None, token_types=None, position_ids=None, use_mtp=False):
        language = self.lm.model
        inputs_embeds = language.embed_tokens(input_ids)
        if pixel_values is not None:
            features = self.visual(pixel_values, grid_thw)
            sizes = (grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
            pieces = torch.split(features, sizes)
            image_mask = (token_types != 0).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, torch.cat(pieces, dim=0))
        if position_ids is None:
            if token_types is None:
                position_ids = torch.arange(input_ids.shape[1])[None].expand(input_ids.shape[0], -1)
            else:
                position_ids = rope_index(input_ids, token_types, grid_thw, self.visual.spatial_merge_size)
        hidden = language(inputs_embeds=inputs_embeds, position_ids=position_ids, ple_input_ids=input_ids)
        logits = [self.lm.lm_head(hidden)]
        if use_mtp and self.mtp is not None:
            cos, sin = language.rotary(
                position_ids if position_ids is not None else torch.arange(hidden.shape[1])[None].expand(hidden.shape[0], -1)
            )
            next_embeds = language.embed_tokens(input_ids)
            logits.append(self.lm.lm_head(self.mtp(hidden, next_embeds, cos, sin)))
        return torch.stack(logits) if len(logits) > 1 else logits[0]

    def load_weights(self, reader, config):
        keys = set(reader.keys())
        for key in reader.keys():
            if key.endswith(("weight_scale_inv", "weight_scale_2")):
                continue
            if self.has_weight(key):
                self.set_weight(key, reader.get(key))
                continue
            match = SHARD.match(key)
            if match:
                base = _upstream_key(match.group(1))
                scale = reader.get(match.group(1) + ".weight_scale")
                target = f"{base}.shards.{match.group(2)}.weight"
                self.set_weight(target, reader.get(key).to(torch.float32) * scale.to(torch.float32))
                continue
            target = _upstream_key(key)
            if target == key or not self.has_weight(target):
                self._unexpected_keys.add(key)
                continue
            tensor = reader.get(key)
            if tensor.dtype in FP8_DTYPES:
                scale_key = key[: -len("weight")] + "weight_scale_inv"
                if scale_key not in keys:
                    raise KeyError(f"Missing FP8 scale for {key}: {scale_key}")
                tensor = dequant_block_fp8(tensor, reader.get(scale_key))
            self.set_weight(target, tensor)
