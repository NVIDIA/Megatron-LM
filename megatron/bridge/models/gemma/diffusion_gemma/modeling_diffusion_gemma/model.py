# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/diffusion_gemma/modeling_diffusion_gemma.py
# and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/src/megatron/bridge/models/diffusion_gemma/modeling_diffusion_gemma.py (single-pass forward)
# Source license: Apache-2.0.

"""Megatron DiffusionGemma encoder/decoder model."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch
from torch import nn
from torch.nn import functional as F

from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.bridge.models.gemma.diffusion_gemma.joint_layout import (
    joint_attention_mask,
    joint_position_index,
)
from megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model import Gemma4VLModel
from megatron.bridge.models.gemma.modules import Gemma3LanguageModelEmbedding
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.enums import AttnMaskType

if TYPE_CHECKING:
    from megatron.core.models.gpt import GPTModel
    from megatron.core.process_groups_config import ProcessGroupCollection


class DiffusionGemmaLanguageModelEmbedding(Gemma3LanguageModelEmbedding):
    """Gemma token embedding with HF DiffusionGemma's scale and padding semantics."""

    padding_idx: Optional[int] = None

    def forward(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor, tokentype_ids: int = None
    ) -> torch.Tensor:
        embeddings = super(Gemma3LanguageModelEmbedding, self).forward(
            input_ids, position_ids, tokentype_ids
        )
        if self.padding_idx is not None:
            # HF uses nn.Embedding(padding_idx=...), so pad lookups never update
            # the pad row. The tied output-head contribution is unaffected.
            is_padding = (input_ids == self.padding_idx).transpose(0, 1)[..., None]
            embeddings = torch.where(is_padding, embeddings.detach(), embeddings)
        scale = torch.tensor(
            self.config.hidden_size**0.5, device=embeddings.device, dtype=embeddings.dtype
        )
        return embeddings * scale


class DiffusionGemmaRMSNorm(nn.Module):
    """RMSNorm with DiffusionGemma's FP32 normalization and optional scale."""

    def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if with_scale:
            self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = hidden_states.float()
        output = output * torch.pow(output.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        if self.with_scale:
            output = output * self.weight.float()
        return output.type_as(hidden_states)


class DiffusionGemmaSelfConditioning(nn.Module):
    """Decoder self-conditioning block from the pinned HF implementation."""

    def __init__(self, hidden_size: int, intermediate_size: int, eps: float) -> None:
        super().__init__()
        self.pre_norm = DiffusionGemmaRMSNorm(hidden_size, eps=eps)
        self.post_norm = DiffusionGemmaRMSNorm(hidden_size, eps=eps, with_scale=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(
        self, inputs_embeds: torch.Tensor, self_conditioning_signal: torch.Tensor
    ) -> torch.Tensor:
        normed = self.pre_norm(self_conditioning_signal)
        signal = self.down_proj(
            F.gelu(self.gate_proj(normed), approximate="tanh") * self.up_proj(normed)
        )
        return self.post_norm(inputs_embeds + signal)


@dataclass
class DiffusionGemmaEncoderOutput:
    """Encoder outputs and optional per-layer attention K/V."""

    last_hidden_state: torch.Tensor
    key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None


@dataclass
class DiffusionGemmaBlockDiffusionOutput:
    """Decoder logits plus the encoder outputs used to produce them."""

    logits: torch.Tensor
    encoder_last_hidden_state: torch.Tensor
    encoder_loss: torch.Tensor | None = None


class DiffusionGemmaModel(Gemma4VLModel):
    """Gemma 4 VL multimodal encoder plus DiffusionGemma decoder-only modules.

    The Megatron language model is the single tied text stack. The HF checkpoint
    stores its tied tensors under ``model.decoder.*``; the encoder reuses them.

    Args:
        config: The transformer config of a ``DiffusionGemmaModelConfig``. It carries the Hugging
            Face sub-configs and token IDs.
        pre_process: Whether to build the vision encoder, the embeddings and the self-conditioning
            block.
        post_process: Whether to build the language-model output layer.
        vp_stage: Virtual pipeline stage.
        build_language_model: Builds the language model from ``pre_process``, ``post_process``
            and ``vp_stage``. Required; ``DiffusionGemmaModelBuilder`` passes it.
        pg_collection: Process groups the builder passes.
    """

    def __init__(
        self,
        config: TransformerConfig,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: Optional[int] = None,
        *,
        build_language_model: Optional[Callable[..., "GPTModel"]] = None,
        pg_collection: Optional["ProcessGroupCollection"] = None,
    ):
        super().__init__(
            config=config,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
            build_language_model=build_language_model,
            pg_collection=pg_collection,
        )
        self._encoder_padding_mask: Optional[torch.Tensor] = None
        embedding = getattr(self.language_model, "embedding", None)
        if isinstance(embedding, Gemma3LanguageModelEmbedding):
            embedding.__class__ = DiffusionGemmaLanguageModelEmbedding
            embedding.padding_idx = getattr(config.text_config, "pad_token_id", None)
        if pre_process:
            # DiffusionGemma's pinned HF reference uses eager vision attention
            # for parity with the model's custom vision masking/cache behavior.
            for module in self.vision_tower.modules():
                module_config = getattr(module, "config", None)
                if module_config is not None and hasattr(module_config, "_attn_implementation"):
                    module_config._attn_implementation = "eager"
            self.self_conditioning = DiffusionGemmaSelfConditioning(
                config.text_config.hidden_size,
                config.text_config.intermediate_size,
                config.text_config.rms_norm_eps,
            )
            target_dtype = getattr(config, "params_dtype", None)
            if target_dtype is not None:
                self.self_conditioning.to(dtype=target_dtype)

    @contextmanager
    def _without_output_head(self):
        original = self.language_model.post_process
        self.language_model.post_process = False
        try:
            yield
        finally:
            self.language_model.post_process = original

    def _tp_group(self):
        # The process groups the encoder forward uses: a builder passes them to the model.
        pg_collection = getattr(self, "pg_collection", None)
        if pg_collection is None:
            pg_collection = getattr(self.config, "_pg_collection", None)
        return pg_collection.tp if pg_collection is not None else None

    def _compute_attention_mask(
        self, input_ids: torch.Tensor, mm_token_type_ids: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        return self._encoder_blocked_mask(input_ids, mm_token_type_ids, self._encoder_padding_mask)

    def _encoder_blocked_mask(
        self,
        input_ids: torch.Tensor,
        mm_token_type_ids: Optional[torch.Tensor],
        padding: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Encoder attention mask (``True`` = blocked) with padding keys removed."""
        blocked = super()._compute_attention_mask(input_ids, mm_token_type_ids=mm_token_type_ids)
        if blocked is None or padding is None:
            return blocked
        valid = padding.to(device=blocked.device, dtype=torch.bool)
        if valid.shape != input_ids.shape:
            raise ValueError(
                f"encoder attention_mask shape {tuple(valid.shape)} != input_ids {tuple(input_ids.shape)}"
            )
        if bool(valid.all()):
            return blocked
        blocked = blocked | ~valid[:, None, None, :]
        # Keep pad-query rows finite. They are never attended by real tokens and
        # are masked out again as decoder K/V prefix positions.
        diagonal = torch.eye(input_ids.shape[1], dtype=torch.bool, device=blocked.device)[
            None, None
        ]
        return blocked & ~(diagonal & ~valid[:, None, :, None])

    def encode(
        self,
        *,
        return_key_values: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> DiffusionGemmaEncoderOutput:
        """Run the multimodal encoder without materializing vocabulary logits."""
        if kwargs.get("labels") is not None or kwargs.get("loss_mask") is not None:
            raise ValueError("encode() does not accept labels or loss_mask")
        key_values = [None] * len(self.language_model.decoder.layers) if return_key_values else None
        hooks = []
        if return_key_values:
            for index, layer in enumerate(self.language_model.decoder.layers):

                def save_key_values(_module, args, call_kwargs, index=index):
                    values = _attention_qkv(args, call_kwargs)
                    key_values[index] = (values[1], values[2])

                hooks.append(
                    layer.self_attention.core_attention.register_forward_pre_hook(
                        save_key_values, with_kwargs=True
                    )
                )
        try:
            self._encoder_padding_mask = attention_mask
            with self._without_output_head():
                hidden = super().forward(**kwargs)
            if self.config.sequence_parallel:
                hidden = gather_from_sequence_parallel_region(
                    hidden, tensor_parallel_output_grad=False, group=self._tp_group()
                )
        finally:
            self._encoder_padding_mask = None
            for hook in hooks:
                hook.remove()
        if return_key_values and any(value is None for value in key_values):
            raise RuntimeError("Failed to capture encoder K/V for every DiffusionGemma layer")
        return DiffusionGemmaEncoderOutput(
            last_hidden_state=hidden.transpose(0, 1).contiguous(), key_values=key_values
        )

    def _decoder_embeddings(
        self,
        decoder_input_ids: torch.Tensor,
        self_conditioning_logits: Optional[torch.Tensor],
        self_conditioning_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        embedding = self.language_model.embedding
        inputs = (
            embedding(input_ids=decoder_input_ids, position_ids=None).transpose(0, 1).contiguous()
        )
        if self_conditioning_logits is None:
            signal = torch.zeros_like(inputs)
        else:
            word_embeddings = embedding.word_embeddings
            weight = word_embeddings.weight
            vocab_size = int(getattr(word_embeddings, "num_embeddings", weight.shape[0]))
            probabilities = self_conditioning_logits[..., :vocab_size].softmax(
                dim=-1, dtype=torch.float32
            )
            start = int(getattr(word_embeddings, "vocab_start_index", 0))
            probabilities = probabilities[..., start : start + weight.shape[0]].to(weight.dtype)
            scale = torch.tensor(
                self.config.hidden_size**0.5, device=inputs.device, dtype=inputs.dtype
            )
            signal = torch.matmul(probabilities, weight) * scale
            if weight.shape[0] != vocab_size:
                signal = reduce_from_tensor_model_parallel_region(
                    signal, group=getattr(word_embeddings, "tp_group", None)
                )
            if self_conditioning_mask is not None:
                signal = signal * self_conditioning_mask.to(signal.dtype)[:, None, None]
        return self.self_conditioning(inputs, signal).transpose(0, 1).contiguous()

    @contextmanager
    def _decoder_attention(
        self, key_values, encoder_attention_mask: Optional[torch.Tensor], canvas_length: int
    ):
        # These hooks exist only during this forward pass, so a backward replay of core attention
        # would run without them: decode() is for inference. Training uses forward(), one pass that
        # recompute replays exactly.
        hooks = []
        for index, layer in enumerate(self.language_model.decoder.layers):
            core = layer.self_attention.core_attention
            old_image_mask = getattr(core, "_image_bidirectional_attention", None)
            if old_image_mask is not None:
                core._image_bidirectional_attention = False
            encoder_key, encoder_value = key_values[index]
            # Sliding layers with bidirectional image attention see the encoder K/V through their
            # left window; every other layer sees all of it.
            window = getattr(core, "_left_window", None) if old_image_mask else None
            is_local = window is not None

            def replace_qkv(
                _module,
                args,
                call_kwargs,
                encoder_key=encoder_key,
                encoder_value=encoder_value,
                is_local=is_local,
                window=window,
            ):
                query, key, value = _attention_qkv(args, call_kwargs)
                prefix_key, prefix_value = encoder_key, encoder_value
                prefix_mask = encoder_attention_mask
                if is_local and prefix_key.shape[0] > window - 1:
                    # Keep the last window - 1 prompt keys (none for a window of one).
                    start = prefix_key.shape[0] - (window - 1)
                    prefix_key = prefix_key[start:]
                    prefix_value = prefix_value[start:]
                    if prefix_mask is not None:
                        prefix_mask = prefix_mask[:, start:]
                key = torch.cat((prefix_key, key), dim=0)
                value = torch.cat((prefix_value, value), dim=0)
                batch = query.shape[1]
                if prefix_mask is None:
                    prefix_mask = torch.ones(
                        (batch, prefix_key.shape[0]), dtype=torch.bool, device=query.device
                    )
                allowed = torch.cat(
                    (
                        prefix_mask.bool(),
                        torch.ones((batch, canvas_length), dtype=torch.bool, device=query.device),
                    ),
                    dim=1,
                )
                blocked = ~allowed[:, None, None, :].expand(batch, 1, query.shape[0], key.shape[0])
                return _replace_attention_args(args, call_kwargs, query, key, value, blocked)

            hooks.append(
                (
                    core,
                    old_image_mask,
                    core.register_forward_pre_hook(replace_qkv, with_kwargs=True),
                )
            )
        try:
            yield
        finally:
            for core, old_image_mask, hook in hooks:
                hook.remove()
                if old_image_mask is not None:
                    core._image_bidirectional_attention = old_image_mask

    def decode(
        self,
        decoder_input_ids: torch.Tensor,
        key_values: list[tuple[torch.Tensor, torch.Tensor]],
        encoder_length: int,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        self_conditioning_logits: Optional[torch.Tensor] = None,
        self_conditioning_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Denoise one canvas from captured encoder K/V and return logits [B, S, V]."""
        hidden = self._decoder_embeddings(
            decoder_input_ids, self_conditioning_logits, self_conditioning_mask
        )
        if self.config.sequence_parallel:
            hidden = scatter_to_sequence_parallel_region(hidden, group=self._tp_group())
        canvas_length = decoder_input_ids.shape[1]
        rotary = self.language_model.rotary_pos_emb(canvas_length, offset=encoder_length)
        with self._decoder_attention(key_values, encoder_attention_mask, canvas_length):
            hidden = self.language_model.decoder(
                hidden_states=hidden, attention_mask=None, rotary_pos_emb=rotary
            )
        weight = self.language_model.shared_embedding_or_output_weight()
        logits, _ = self.language_model.output_layer(
            hidden, weight=weight, runtime_gather_output=True
        )
        return logits.transpose(0, 1).float().contiguous()

    def forward(
        self,
        input_ids: torch.LongTensor,
        decoder_input_ids: torch.LongTensor,
        position_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_position_ids: Optional[torch.LongTensor] = None,
        mm_token_type_ids: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        self_conditioning_logits: Optional[torch.Tensor] = None,
        self_conditioning_mask: Optional[torch.Tensor] = None,
        encoder_target_ids: Optional[torch.Tensor] = None,
        encoder_target_mask: Optional[torch.Tensor] = None,
    ) -> DiffusionGemmaBlockDiffusionOutput:
        """Run the encoder and the denoising decoder as one pass over ``[prompt | clean | noisy]``.

        Both roles share one layer stack. A per-layer-type attention mask and per-token RoPE
        positions reproduce ``encode()`` followed by ``decode()`` (and, for the encoder loss,
        ``encode()`` over the prompt and the clean canvas), and nothing crosses between the roles
        except attention inputs. Activation recompute therefore replays the same function, and the
        prompt is encoded once. ``position_ids`` is accepted for compatibility; the positions
        follow the joint layout.
        """
        del position_ids
        if encoder_target_ids is not None and encoder_target_mask is None:
            raise ValueError("encoder_target_mask is required with encoder_target_ids")
        window = self.config.window_size
        if not isinstance(window, int):
            raise ValueError(f"DiffusionGemma expects an integer sliding window, got {window!r}")
        prompt_length = input_ids.shape[1]
        canvas_length = decoder_input_ids.shape[1]
        prompt_valid = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if encoder_attention_mask is None
            else encoder_attention_mask.to(device=input_ids.device, dtype=torch.bool)
        )
        segment_ids, segment_valid, segment_types = input_ids, prompt_valid, mm_token_type_ids
        if encoder_target_ids is not None:
            segment_ids = torch.cat((input_ids, encoder_target_ids), dim=1)
            target_valid = encoder_target_mask.to(device=prompt_valid.device, dtype=torch.bool)
            segment_valid = torch.cat((prompt_valid, target_valid), dim=1)
            if mm_token_type_ids is not None:
                segment_types = torch.cat(
                    (mm_token_type_ids, torch.zeros_like(encoder_target_ids)), dim=1
                )
        encoder_length = segment_ids.shape[1]

        # GPTModel.forward() starts each microbatch's activation-offload and paged-stash chunks;
        # this pass calls the decoder directly, so it starts them itself.
        if self.config.fine_grained_activation_offloading:
            self.language_model.preprocess_for_fine_grained_offloading()
        if self.config.moe_paged_stash:
            self.language_model.preprocess_for_paged_stash()

        segment_embeds, _ = self._embed_inputs(
            segment_ids, pixel_values=pixel_values, image_position_ids=image_position_ids
        )
        canvas_embeds = self._decoder_embeddings(
            decoder_input_ids, self_conditioning_logits, self_conditioning_mask
        )
        hidden = torch.cat((segment_embeds, canvas_embeds), dim=0)  # [S, B, H]
        encoder_blocked = self._encoder_blocked_mask(segment_ids, segment_types, segment_valid)
        full_encoder_blocked = None
        if not self.config.global_image_bidirectional_attention:
            # encode()'s global layers then keep image tokens causal: no token counts as image.
            full_encoder_blocked = self._encoder_blocked_mask(
                segment_ids, torch.zeros_like(segment_ids), segment_valid
            )
        attention_mask = joint_attention_mask(
            encoder_blocked, prompt_valid, canvas_length, window, full_encoder_blocked
        )
        rotary = self.language_model.rotary_pos_emb(
            max(encoder_length, prompt_length + canvas_length)
        )
        index = joint_position_index(
            encoder_length, prompt_length, canvas_length, device=hidden.device
        )
        if isinstance(rotary, tuple):
            rotary = tuple(part.index_select(0, index) for part in rotary)
        else:
            rotary = rotary.index_select(0, index)

        tp_group = self._tp_group()
        if self.config.sequence_parallel:
            hidden = scatter_to_sequence_parallel_region(hidden, group=tp_group)
        hidden = self.language_model.decoder(
            hidden_states=hidden, attention_mask=attention_mask, rotary_pos_emb=rotary
        )
        if self.config.sequence_parallel:
            # Every consumer re-scatters its slice, so the full-sequence gradient is already reduced.
            hidden = gather_from_sequence_parallel_region(
                hidden, tensor_parallel_output_grad=False, group=tp_group
            )

        canvas_hidden = hidden[encoder_length:]
        if self.config.sequence_parallel:
            canvas_hidden = scatter_to_sequence_parallel_region(canvas_hidden, group=tp_group)
        weight = self.language_model.shared_embedding_or_output_weight()
        logits, _ = self.language_model.output_layer(
            canvas_hidden, weight=weight, runtime_gather_output=True
        )
        logits = logits.transpose(0, 1).float().contiguous()
        encoder_loss = None
        if encoder_target_ids is not None:
            # Only positions that predict target tokens contribute to the loss. Project just those
            # hidden states: full-sequence vocabulary logits are O(prompt length x vocab) and
            # dominate memory for long multimodal prompts.
            target_length = encoder_target_ids.shape[1]
            clean_hidden = hidden[prompt_length - 1 : prompt_length - 1 + target_length]
            targets = encoder_target_ids.masked_fill(~target_valid, -100)
            tp_size = self.config.tensor_model_parallel_size
            if self.config.sequence_parallel and target_length % tp_size:
                pad = tp_size - target_length % tp_size
                clean_hidden = F.pad(clean_hidden, (0, 0, 0, 0, 0, pad))
                targets = F.pad(targets, (0, pad), value=-100)
            if self.config.sequence_parallel:
                clean_hidden = scatter_to_sequence_parallel_region(clean_hidden, group=tp_group)
            clean_logits, _ = self.language_model.output_layer(
                clean_hidden, weight=weight, runtime_gather_output=True
            )
            vocab_size = self.config.text_config.vocab_size
            clean_logits = clean_logits.transpose(0, 1)[..., :vocab_size].float()
            # Mean over the scored targets; zero, not NaN, when a microbatch scores none.
            encoder_loss = F.cross_entropy(
                clean_logits.reshape(-1, vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ) / (targets != -100).sum().clamp(min=1)
        return DiffusionGemmaBlockDiffusionOutput(
            logits=logits,
            encoder_last_hidden_state=hidden[:prompt_length].transpose(0, 1).contiguous(),
            encoder_loss=encoder_loss,
        )

    def freeze(
        self,
        freeze_language_model: bool,
        freeze_vision_model: bool,
        freeze_vision_projection: bool,
        freeze_audio_model: bool = False,
        freeze_audio_projection: bool = False,
        freeze_self_conditioning: bool = False,
    ):
        super().freeze(
            freeze_language_model=freeze_language_model,
            freeze_vision_model=freeze_vision_model,
            freeze_vision_projection=freeze_vision_projection,
            freeze_audio_model=freeze_audio_model,
            freeze_audio_projection=freeze_audio_projection,
        )
        if freeze_self_conditioning and hasattr(self, "self_conditioning"):
            for param in self.self_conditioning.parameters():
                param.requires_grad = False


def _attention_qkv(args, kwargs):
    if len(args) >= 3:
        return args[:3]
    return kwargs["query"], kwargs["key"], kwargs["value"]


def _replace_attention_args(args, kwargs, query, key, value, attention_mask):
    args = list(args)
    if len(args) >= 3:
        args[:3] = [query, key, value]
    else:
        kwargs.update(query=query, key=key, value=value)
    if len(args) >= 4:
        args[3] = attention_mask
    else:
        kwargs["attention_mask"] = attention_mask
    if len(args) >= 5:
        args[4] = AttnMaskType.arbitrary
    else:
        kwargs["attn_mask_type"] = AttnMaskType.arbitrary
    return tuple(args), kwargs
