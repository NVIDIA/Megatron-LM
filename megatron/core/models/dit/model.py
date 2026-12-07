# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Specification-driven packed video/audio diffusion transformer."""

from copy import copy
from dataclasses import dataclass

import torch

from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.spec_utils import ModuleSpec, build_module

from .config import DiTConfig
from .transformer_block import DiTTransformerBlock


@dataclass
class DiTModelSubmodules:
    """Module specifications for a packed video/audio diffusion transformer.

    Projections, timestep embedding, rotary embedding and refiner normalization
    bind their constructor arguments in their specs. Layer specs and output
    normalization receive config and pg_collection at construction.
    """

    proj_in: ModuleSpec | type
    audio_proj_in: ModuleSpec | type
    context_embedder: ModuleSpec | type
    time_embedder: ModuleSpec | type
    rope: ModuleSpec | type
    refiner_layer: ModuleSpec | type
    refiner_norm: ModuleSpec | type
    transformer_layer: ModuleSpec | type
    norm_out: ModuleSpec | type
    proj_out: ModuleSpec | type
    audio_proj_out: ModuleSpec | type


def _validate_packed_boundaries(boundaries, num_rows, max_seqlen, name):
    """Validate packed endpoints once, before dense attention can omit them.

    CUDA asserts stay on device; no per-block scalar copies or synchronization.
    Nondecreasing offsets preserve existing support for empty document spans.
    """
    if boundaries.ndim != 1 or boundaries.numel() < 2:
        raise ValueError(f"{name} must be a one-dimensional sequence of at least two offsets")
    if boundaries.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} offsets must have an integer dtype")
    if max_seqlen < 0:
        raise ValueError(f"{name} max_seqlen must be nonnegative")
    lengths = boundaries[1:] - boundaries[:-1]
    valid = (
        (boundaries[0] == 0)
        & (boundaries[-1] == num_rows)
        & (lengths >= 0).all()
        & (lengths.max() == max_seqlen)
    )
    message = f"{name} must span [0, {num_rows}] monotonically with max length {max_seqlen}"
    if boundaries.device.type == "cpu":
        if not bool(valid):
            raise ValueError(message)
    else:
        torch._assert_async(valid, message)


def _validate_context_parallel_boundaries(boundaries, padded, num_rows, max_seqlen, cp_size):
    """Validate global document lengths for a local zigzag-partitioned stream."""
    if padded is None:
        raise ValueError("Context parallel DiT requires cu_seqlens_padded")
    _validate_packed_boundaries(padded, num_rows * cp_size, max_seqlen, "cu_seqlens_padded")
    if boundaries.shape != padded.shape or boundaries.dtype != torch.int32:
        raise ValueError("Context parallel cu_seqlens must be int32 with the padded offsets' shape")
    if padded.dtype != torch.int32 or boundaries.device != padded.device:
        raise ValueError("Context parallel offsets must be int32 on the same device")
    lengths = boundaries[1:] - boundaries[:-1]
    padded_lengths = padded[1:] - padded[:-1]
    valid = (
        (boundaries[0] == 0)
        & (lengths >= 0).all()
        & (lengths <= padded_lengths).all()
        & (padded_lengths.remainder(2 * cp_size) == 0).all()
    )
    message = "Context parallel document lengths must fit padding aligned to 2 * CP"
    if boundaries.device.type == "cpu":
        if not bool(valid):
            raise ValueError(message)
    else:
        torch._assert_async(valid, message)


class DiTTokenRefiner(MegatronModule):
    """Independent refiner blocks process only the packed text-condition rows."""

    def __init__(self, config, num_layers, layer_spec, norm_spec, pg_collection=None):
        # Every CP rank refines the complete text, then selects its trunk rows.
        # Native TE explicitly allows CP1 config with an existing CP group;
        # keeping the group collection preserves normal parameter ownership.
        if config.context_parallel_size > 1:
            config = copy(config)
            config.context_parallel_size = 1
        super().__init__(config)
        self.refiner_blocks = DiTTransformerBlock(config, num_layers, layer_spec, pg_collection)
        self.final_norm = build_module(norm_spec)

    def forward(self, hidden, cu_seqlens, max_seqlen):
        """Refine the complete text stream and apply its final normalization."""
        return self.final_norm(self.refiner_blocks(hidden, cu_seqlens, max_seqlen))


class DiTModel(MegatronModule):
    """Packed DiT with native Megatron optimizer, mixed precision and FSDP integration.

    Pass a DiTBatch object to preserve FP32 latent/timestep inputs through
    Float16Module. Outputs are video/audio velocity rows in the batch's
    modality-index order. Encoders, VAE and a diffusion sampler are not part of
    this transformer.
    """

    def __init__(
        self,
        config,
        dit_config: DiTConfig,
        submodules: DiTModelSubmodules,
        pg_collection=None,
        keep_in_fp32_modules=(),
        pre_process=True,
        post_process=True,
        vp_stage=None,
    ):
        super().__init__(config)
        dit_config.validate_transformer_config(config)
        if not pre_process or not post_process or vp_stage is not None:
            raise ValueError("DiT currently requires a complete, non-pipelined model")
        if config.transformer_impl == "transformer_engine":
            if pg_collection is None or pg_collection.tp is None:
                raise ValueError(
                    "Transformer Engine DiT requires an explicit TP=1 ProcessGroupCollection"
                )
        if config.context_parallel_size > 1:
            cp_group = getattr(pg_collection, "cp", None)
            if cp_group is None or cp_group.size() != config.context_parallel_size:
                raise ValueError("DiT requires a CP group matching context_parallel_size")
        self.dit_config = dit_config
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp if pg_collection is not None else None
        self.pre_process = pre_process
        self.post_process = post_process
        self.vp_stage = vp_stage
        self.share_embeddings_and_output_weights = False
        self._keep_in_fp32_modules = tuple(keep_in_fp32_modules)
        self.proj_in = build_module(submodules.proj_in)
        self.audio_proj_in = build_module(submodules.audio_proj_in)
        self.context_embedder = build_module(submodules.context_embedder)
        self.time_embedder = build_module(submodules.time_embedder)
        self.rope = build_module(submodules.rope)
        self.token_refiner = DiTTokenRefiner(
            config,
            dit_config.num_refiner_layers,
            submodules.refiner_layer,
            submodules.refiner_norm,
            pg_collection,
        )
        self.transformer_blocks = DiTTransformerBlock(
            config, config.num_layers, submodules.transformer_layer, pg_collection
        )
        self.norm_out = build_module(
            submodules.norm_out, config=config, pg_collection=pg_collection
        )
        self.proj_out = build_module(submodules.proj_out)
        self.audio_proj_out = build_module(submodules.audio_proj_out)
        for name in self._keep_in_fp32_modules:
            module = getattr(self, name)
            for tensor in tuple(module.parameters()) + tuple(module.buffers()):
                mark_keep_in_fp32(tensor)

    def set_input_tensor(self, input_tensor):
        """Satisfy Megatron's scheduler contract while rejecting pipeline inputs."""
        if input_tensor is not None and not (
            isinstance(input_tensor, (list, tuple)) and all(x is None for x in input_tensor)
        ):
            raise ValueError("DiT does not accept pipeline-stage input tensors")

    def forward(self, batch):
        """Predict packed video and audio velocities from a DiTBatch."""
        return self._forward_packed(**batch.model_inputs)

    def _forward_packed(
        self,
        hidden_states,
        audio_hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        audio_indices,
        text_indices,
        cu_seqlens,
        max_seqlen,
        cu_seqlens_text,
        max_seqlen_text,
        cu_seqlens_padded=None,
        text_source_indices=None,
        context_parallel_size=1,
    ):
        if context_parallel_size != self.config.context_parallel_size:
            raise ValueError("DiT batch and model context_parallel_size must match")
        if context_parallel_size > 1:
            _validate_context_parallel_boundaries(
                cu_seqlens,
                cu_seqlens_padded,
                position_ids.shape[0],
                max_seqlen,
                context_parallel_size,
            )
            if text_source_indices is None or text_source_indices.shape != text_indices.shape:
                raise ValueError(
                    "Context parallel DiT requires one text_source_indices entry per local text row"
                )
        else:
            _validate_packed_boundaries(cu_seqlens, position_ids.shape[0], max_seqlen, "cu_seqlens")
            if cu_seqlens_padded is not None or text_source_indices is not None:
                raise ValueError("CP1 DiT expects an unsharded batch without CP metadata")
        _validate_packed_boundaries(
            cu_seqlens_text, encoder_hidden_states.shape[0], max_seqlen_text, "cu_seqlens_text"
        )
        rotary = self.rope(position_ids)
        video = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        text = self.token_refiner(text, cu_seqlens_text, max_seqlen_text)
        if text_source_indices is not None:
            text = text.index_select(0, text_source_indices)
        hidden = text.new_zeros((position_ids.shape[0], self.config.hidden_size))
        hidden = hidden.index_copy(0, text_indices, text)
        hidden = hidden.index_copy(0, video_indices, video.to(text.dtype))
        hidden = hidden.index_copy(0, audio_indices, audio.to(text.dtype))
        embedding = self.time_embedder(timestep)
        adaln_indices = timestep_indices * self.dit_config.modality_count + token_tags
        hidden = self.transformer_blocks(
            hidden, cu_seqlens, max_seqlen, rotary, embedding, adaln_indices, cu_seqlens_padded
        )
        hidden = self.norm_out(hidden, embedding, timestep_indices).to(self.proj_out.weight.dtype)
        # Both heads run on the packed stream, then select their modality's rows.
        return (
            self.proj_out(hidden).index_select(0, video_indices),
            self.audio_proj_out(hidden).index_select(0, audio_indices),
        )
