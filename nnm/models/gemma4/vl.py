import torch
import torch.nn.functional as F
from torch import nn

from nnm.layers.attention_mask import make_causal_mask
from nnm.layers.norm import RMSNorm
from nnm.layers.rope import RoPE
from nnm.models.gemma4.audio import Gemma4AudioModel, Gemma4AudioRelPositionalEncoding
from nnm.models.gemma4.common import text_rope
from nnm.models.gemma4.language import Gemma4TextModel
from nnm.models.gemma4.vision import Gemma4VisionModel, Gemma4VisionRotaryEmbedding
from nnm.pretrained import PretrainedModel


class Gemma4MultimodalEmbedder(nn.Module):
    def __init__(self, multimodal_config, text_config):
        super().__init__()
        multimodal_hidden_size = getattr(multimodal_config, "output_proj_dims", multimodal_config.hidden_size)
        self.embedding_projection = nn.Linear(multimodal_hidden_size, text_config.hidden_size, bias=False)
        self.embedding_pre_projection_norm = RMSNorm(multimodal_hidden_size, eps=multimodal_config.rms_norm_eps, affine=False)

    def forward(self, inputs_embeds):
        return self.embedding_projection(self.embedding_pre_projection_norm(inputs_embeds))


def get_block_sequence_ids_for_mask(mm_token_type_ids, device):
    mm_token_type_ids = mm_token_type_ids.to(device)
    is_vision = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
    is_prev = torch.roll(is_vision, shifts=1, dims=-1)
    is_prev[..., 0] = False
    group_ids = torch.cumsum((is_vision & ~is_prev).int(), dim=1) - 1
    return torch.where(is_vision, group_ids, -1)


def vision_mask_mapping(text_config, inputs_embeds, attention_mask, cache, position_ids, block_sequence_ids):
    seq_len = inputs_embeds.shape[1]
    kv_len = seq_len if cache is None else cache.get_seq_length()
    cache_len = kv_len - seq_len
    padding = attention_mask.bool() if attention_mask is not None and not isinstance(attention_mask, dict) else None
    full_mask = make_causal_mask(seq_len, kv_len, cache_len, inputs_embeds.device, torch.float32, attn_mask=padding)

    q_pos = torch.arange(seq_len, device=inputs_embeds.device)[:, None] + cache_len
    kv_pos = torch.arange(kv_len, device=inputs_embeds.device)[None, :]
    causal = kv_pos <= q_pos
    q_blocks = block_sequence_ids[:, -seq_len:, None]
    kv_blocks = block_sequence_ids[:, -kv_len:][:, None, :]
    blockwise = (q_blocks >= 0) & (q_blocks == kv_blocks)
    allowed = causal | blockwise
    if text_config.sliding_window is not None:
        allowed = allowed & ((q_pos - kv_pos) < text_config.sliding_window)
    sliding = (~allowed).float().masked_fill(allowed, float("-inf"))[None, None]
    if padding is not None:
        sliding = sliding.masked_fill(~padding[:, None, None, :], float("-inf"))
    return {"full_attention": full_mask, "sliding_attention": sliding}


class Gemma4Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        text_config = config.text_config
        self.vocab_size = text_config.vocab_size
        self.vision_tower = Gemma4VisionModel(config.vision_config) if config.vision_config is not None else None
        self.audio_tower = Gemma4AudioModel(config.audio_config) if config.audio_config is not None else None
        self.language_model = Gemma4TextModel(text_config)
        self.embed_vision = (
            Gemma4MultimodalEmbedder(config.vision_config, text_config) if config.vision_config is not None else None
        )
        self.embed_audio = (
            Gemma4MultimodalEmbedder(config.audio_config, text_config) if config.audio_config is not None else None
        )

    def get_per_layer_input_embeddings(self):
        return self.language_model.embed_tokens_per_layer

    def get_placeholder_mask(self, input_ids, inputs_embeds=None):
        if input_ids is not None:
            return (
                input_ids == self.config.image_token_id,
                input_ids == self.config.video_token_id,
                input_ids == self.config.audio_token_id,
            )
        scales = {
            name: self.language_model.embed_tokens(
                torch.full((), getattr(self.config, key), dtype=torch.long, device=inputs_embeds.device)
            )
            for name, key in (
                ("image", "image_token_id"),
                ("video", "video_token_id"),
                ("audio", "audio_token_id"),
            )
        }
        return tuple((inputs_embeds == emb).all(-1) for emb in scales.values())

    def get_image_features(self, pixel_values, image_position_ids):
        hidden = self.vision_tower(pixel_values, image_position_ids)
        pooled = self.embed_vision(hidden)
        output_length = pixel_values.shape[-2] // (self.config.vision_config.pooling_kernel_size**2)
        k_squared = int((image_position_ids.shape[1] // output_length) ** 0.5) ** 2
        non_pad = (image_position_ids != -1).all(dim=-1)
        return torch.split(pooled, (non_pad.sum(dim=-1) // k_squared).tolist())

    def get_video_features(self, pixel_values_videos, video_position_ids, num_frames_per_video):
        hidden = self.vision_tower(pixel_values_videos, video_position_ids)
        pooled = self.embed_vision(hidden)
        k_squared = self.config.vision_config.pooling_kernel_size**2
        non_pad = (video_position_ids != -1).all(dim=-1)
        per_frame = non_pad.sum(dim=-1) // k_squared
        sizes = [int(frame_tokens.sum()) for frame_tokens in torch.split(per_frame, num_frames_per_video.tolist())]
        return torch.split(pooled, sizes)

    def get_audio_features(self, input_features, input_features_mask):
        hidden, output_mask = self.audio_tower(input_features, input_features_mask)
        return self.embed_audio(hidden), output_mask

    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        position_ids=None,
        cache=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        image_position_ids=None,
        video_position_ids=None,
        num_frames_per_video=None,
        per_layer_inputs=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("exactly one of input_ids or inputs_embeds is required")
        image_mask, video_mask, audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds)
        multimodal_mask = image_mask | video_mask | audio_mask

        llm_input_ids = None
        if inputs_embeds is None:
            llm_input_ids = torch.where(multimodal_mask, self.config.text_config.pad_token_id, input_ids)
            inputs_embeds = self.language_model.embed_tokens(llm_input_ids)

        if per_layer_inputs is None and self.config.text_config.hidden_size_per_layer_input:
            llm_inputs_embeds = None
            if llm_input_ids is None:
                pad_embedding = self.language_model.embed_tokens.weight[self.config.text_config.pad_token_id]
                llm_inputs_embeds = torch.where(
                    multimodal_mask[..., None].to(inputs_embeds.device), pad_embedding.view(1, 1, -1), inputs_embeds
                )
            per_layer_inputs = self.language_model.get_per_layer_inputs(llm_input_ids, llm_inputs_embeds)

        if pixel_values is not None:
            features = torch.cat(self.get_image_features(pixel_values, image_position_ids), dim=0).to(inputs_embeds.dtype)
            mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds)
            if mask.sum() != features.numel():
                raise ValueError("image features and image token slots do not match")
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)

        if pixel_values_videos is not None:
            features = torch.cat(
                self.get_video_features(pixel_values_videos, video_position_ids, num_frames_per_video), dim=0
            ).to(inputs_embeds.dtype)
            mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds)
            if mask.sum() != features.numel():
                raise ValueError("video features and video token slots do not match")
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)

        if input_features is not None and input_features_mask is not None:
            features, output_mask = self.get_audio_features(input_features, input_features_mask)
            features = features[output_mask.to(features.device)]
            mask = audio_mask.unsqueeze(-1).expand_as(inputs_embeds)
            if mask.sum() != features.numel():
                raise ValueError("audio features and audio token slots do not match")
            inputs_embeds = inputs_embeds.masked_scatter(mask, features.to(inputs_embeds.dtype))

        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)[None] + past

        masks = attention_mask
        if not isinstance(masks, dict):
            text_config = self.config.text_config
            if text_config.get("use_bidirectional_attention") == "vision" and mm_token_type_ids is not None:
                blocks = get_block_sequence_ids_for_mask(mm_token_type_ids, inputs_embeds.device)
                masks = vision_mask_mapping(text_config, inputs_embeds, attention_mask, cache, position_ids, blocks)
            else:
                masks = self.language_model._mask_mapping(inputs_embeds, attention_mask, cache, position_ids)

        return self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=masks,
            position_ids=position_ids,
            cache=cache,
            per_layer_inputs=per_layer_inputs,
        )


class Gemma4ForConditionalGeneration(PretrainedModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Gemma4Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight
        self.final_logit_softcapping = config.text_config.get("final_logit_softcapping")

    def _materialize_buffers(self, config):
        device = getattr(self, "_load_device", torch.device("cpu"))
        language = self.model.language_model
        language.embed_tokens.embed_scale = torch.tensor(language.config.hidden_size**0.5, device=device)
        if language.hidden_size_per_layer_input:
            language.embed_tokens_per_layer.embed_scale = torch.tensor(language.hidden_size_per_layer_input**0.5, device=device)
        language.rotary_emb = {
            kind: RoPE(rope.inv_freq.to(device), rope.scaling) for kind, rope in text_rope(language.config).items()
        }
        if self.model.vision_tower is not None:
            vision_rope = Gemma4VisionRotaryEmbedding(config.vision_config)
            vision_rope.inv_freq = vision_rope.inv_freq.to(device)
            self.model.vision_tower.encoder.rotary_emb = vision_rope
        if self.model.audio_tower is not None:
            rel_pos = Gemma4AudioRelPositionalEncoding(config.audio_config)
            rel_pos.inv_timescales = rel_pos.inv_timescales.to(device)
            self.model.audio_tower.rel_pos_enc = rel_pos
            softcap = torch.tensor(config.audio_config.attention_logit_cap, device=device)
            for layer in self.model.audio_tower.layers:
                layer.self_attn.softcap = softcap

    def load_weights(self, reader, config):
        expected = set(self.state_dict())
        for key, tensor in reader.tensors():
            target = "model.language_model.embed_tokens.weight" if key == "lm_head.weight" else key
            if target in expected:
                self.set_weight(target, tensor)
                if key != target:
                    self._loaded_keys.add(key)
            else:
                self._unexpected_keys.add(key)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight
        self._loaded_keys.add("lm_head.weight")
        self._materialize_buffers(config)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        hidden, _ = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        logits = self.lm_head(hidden)
        if self.final_logit_softcapping is not None:
            logits = torch.tanh(logits / self.final_logit_softcapping) * self.final_logit_softcapping
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1))
        return logits, loss
