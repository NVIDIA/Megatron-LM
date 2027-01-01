# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import warnings
from typing import Literal, Optional

import torch
from torch import Tensor

from megatron.core import tensor_parallel
from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.bert.bert_lm_head import BertLMHead
from megatron.core.models.bert.pooler import Pooler
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.attention import SelfAttentionSubmodules
from megatron.core.transformer.dot_product_attention import (
    DotProductAttention as MCoreDotProductAttention,
)
from megatron.core.transformer.enums import AttnBackend, AttnMaskType, ModelType
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules
from megatron.core.transformer.utils import get_linear_layer
from megatron.core.utils import deprecate_inference_params, get_pg_size, is_te_min_version


class BertModel(LanguageModule):
    """Transformer language model.

    Args:
        config (TransformerConfig): transformer config
        num_tokentypes (int) : Set to 2 when args.bert_binary_head is True, and 0 otherwise.
            Defaults to 0.
        transformer_layer_spec (ModuleSpec): Specifies module to use for transformer layers
        vocab_size (int): vocabulary size
        max_sequence_length (int): maximum size of sequence. This is used for positional embedding
        pre_process (bool): Include embedding layer (used with pipeline parallelism)
        post_process (bool): Include an output layer (used with pipeline parallelism)
        parallel_output (bool): Do not gather the outputs, keep them split across tensor parallel
            ranks
        share_embeddings_and_output_weights (bool): When True, input embeddings and output logit
            weights are shared. Defaults to False.
        position_embedding_type (string): Position embedding type.
            Options ['learned_absolute', 'rope']. Defaults is 'learned_absolute'.
        rotary_percent (float): Percent of rotary dimension to use for rotary position embeddings.
            Defaults to 1.0 (100%). Ignored unless position_embedding_type is 'rope'.
        vp_stage (int): Virtual pipeline stage.
        apply_lm_head (bool): Whether to transform the encoder's final hidden states with
            ``BertLMHead`` (dense + GeLU + LayerNorm) before the vocabulary projection.
            Defaults to True. Set to False for architectures whose output projection is
            applied directly to the encoder output (e.g. models with their own final norm),
            bypassing BERT's dense+GeLU+LayerNorm transform.
        output_layer_bias (bool): Whether to include a bias in the vocabulary projection.
            Defaults to True for backward compatibility.
    """

    def __init__(
        self,
        config: TransformerConfig,
        num_tokentypes: int,
        transformer_layer_spec: ModuleSpec,
        vocab_size: int,
        max_sequence_length: int,
        pre_process: bool = True,
        post_process: bool = True,
        fp16_lm_cross_entropy: bool = False,
        parallel_output: bool = True,
        share_embeddings_and_output_weights: bool = False,
        position_embedding_type: Literal['learned_absolute', 'rope'] = 'learned_absolute',
        rotary_percent: float = 1.0,
        seq_len_interpolation_factor: Optional[float] = None,
        add_binary_head=True,
        return_embeddings=False,
        vp_stage: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        apply_lm_head: bool = True,
        output_layer_bias: bool = True,
    ):
        super(BertModel, self).__init__(config=config, pg_collection=pg_collection)
        if self.config.cross_entropy_mxfp8_grad:
            # Only GPTModel builds the MXFP8 LM head that takes an MXFP8 logits gradient.
            raise ValueError(
                "cross_entropy_mxfp8_grad requires GPTModel's MXFP8 LM head; "
                "BertModel builds a BF16 LM head."
            )

        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        if return_embeddings:
            assert post_process and add_binary_head

        self.config: TransformerConfig = config
        self.transformer_layer_spec: ModuleSpec = transformer_layer_spec
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.pre_process = pre_process
        self.post_process = post_process
        self.fp16_lm_cross_entropy = fp16_lm_cross_entropy
        self.parallel_output = parallel_output
        self.share_embeddings_and_output_weights = share_embeddings_and_output_weights
        self.position_embedding_type = position_embedding_type
        self.add_binary_head = add_binary_head
        self.return_embeddings = return_embeddings
        self.vp_stage = vp_stage
        self.apply_lm_head = apply_lm_head
        self.output_layer_bias = output_layer_bias

        # megatron core pipelining currently depends on model type
        self.model_type = ModelType.encoder_or_decoder

        self.attn_mask_dimensions = self._sanity_check_attention_and_get_attn_mask_dimension()

        # Embeddings.
        if self.pre_process:
            self.embedding = LanguageModelEmbedding(
                config=self.config,
                vocab_size=self.vocab_size,
                max_sequence_length=self.max_sequence_length,
                position_embedding_type=position_embedding_type,
                num_tokentypes=num_tokentypes,
                tp_group=self.tp_group,
                pg_collection=self.pg_collection,
            )

        if self.position_embedding_type == 'rope':
            self.rotary_pos_emb = RotaryEmbedding(
                kv_channels=self.config.kv_channels,
                rotary_percent=rotary_percent,
                rotary_interleaved=self.config.rotary_interleaved,
                seq_len_interpolation_factor=seq_len_interpolation_factor,
                use_cpu_initialization=self.config.use_cpu_initialization,
                cp_group=self.cp_group,
            )

        # Transformer.
        self.encoder = TransformerBlock(
            config=self.config,
            spec=self.transformer_layer_spec,
            pre_process=self.pre_process,
            post_process=self.post_process,
            vp_stage=vp_stage,
            name="encoder",
            pg_collection=self.pg_collection,
        )

        # Output
        if post_process:
            # TODO: Make sure you are passing in the mpu_vocab_size properly
            self.lm_head = BertLMHead(config.hidden_size, config) if self.apply_lm_head else None

            self.output_layer = tensor_parallel.ColumnParallelLinear(
                config.hidden_size,
                self.vocab_size,
                config=config,
                init_method=(
                    config.embedding_init_method
                    if config.use_mup and not self.share_embeddings_and_output_weights
                    else config.init_method
                ),
                bias=self.output_layer_bias,
                skip_bias_add=False,
                gather_output=not self.parallel_output,
                skip_weight_param_allocation=pre_process and share_embeddings_and_output_weights,
                tp_group=self.tp_group,
                pg_collection=self.pg_collection,
            )

            self.binary_head = None
            if self.add_binary_head:
                # TODO: Shoudl switch this to TE ?
                self.binary_head = get_linear_layer(
                    config.hidden_size, 2, config.init_method, config.perform_initialization
                )

                self.pooler = Pooler(
                    config.hidden_size,
                    config.init_method,
                    config,
                    config.sequence_parallel,
                    tp_group=self.tp_group,
                )

        if self.pre_process or self.post_process:
            self.setup_embeddings_and_output_layer()

    # pylint: disable=line-too-long
    def _sanity_check_attention_and_get_attn_mask_dimension(self) -> str:
        """We do some checks and return attention mask dimensions for self attention

        Transformer engine library underwent a lot of change. So we need to change dimensions of
        the attention mask depending on the TE version. We also santiy check some arguments.

        1. If we use local version of attention dimension of the mask is [b,1,s,s]
        2. If we use transformer engine > 1.10 we support all 3 backends with padding mask and [b,1,s,s]
        3. If we use transformer engine >= 1.7 but less than 1.10
          a ) Flash and Fused attention uses padding mask with [b,1,1,s]
          b ) Unfused attention works with arbitrary mask with [b,1,s,s]
        4. If we use transformer engine < 1.7
          Flash and fused attention is not supported. Unfused attention will work with padding mask [b,1,s,s]

        Default if you dont set any NVTE_ATTN flag will it will just use the fused path for transformer engine version >= 1.7 and unfused path for other

        Args:
            transformer_layer_spec (ModuleSpec): The transformer layer spec

        Returns:
            str: A string showing the format of the attn mask dimensions
        """
        attention_backend = self.config.attention_backend
        attn_mask_dimensions = None
        assert isinstance(self.transformer_layer_spec.submodules, TransformerLayerSubmodules)
        assert isinstance(
            self.transformer_layer_spec.submodules.self_attention.submodules,
            SelfAttentionSubmodules,
        )
        # For local layer spec we just use b1ss
        if (
            self.transformer_layer_spec.submodules.self_attention.submodules.core_attention
            == MCoreDotProductAttention
        ):
            assert attention_backend in [
                AttnBackend.local,
                AttnBackend.auto,
            ], f'Expected AttnBackend to be local or auto while using mcore self attention, but found {attention_backend}. Set --attn-backend to local or dont use MCore SelfAttention submodule in layer specs'
            attn_mask_dimensions = "b1ss"
        else:
            attn_mask_type = self.transformer_layer_spec.submodules.self_attention.params[
                'attn_mask_type'
            ]
            # For TE >= 1.10 (We always use padding mask and use b11s)
            if is_te_min_version("1.10.0"):
                attn_mask_dimensions = "b11s"
                if attn_mask_type != AttnMaskType.padding:
                    warnings.warn(
                        f'For TE versions >= 1.10 , flash/fused/unfused support padding mask. Setting attention mask from {attn_mask_type} to padding'
                    )
                    self.transformer_layer_spec.submodules.self_attention.params[
                        'attn_mask_type'
                    ] = AttnMaskType.padding
            # For 1.7 >= TE < 1.10 flash and fused path use padding mask with b11s and unfused path uses arbitrary mask with b1ss
            elif is_te_min_version("1.7.0"):
                if attention_backend in [AttnBackend.flash, AttnBackend.fused, AttnBackend.auto]:
                    attn_mask_dimensions = "b11s"
                else:
                    if attn_mask_type != AttnMaskType.arbitrary:
                        warnings.warn(
                            f'For TE versions >= 1.7 but < 1.10 , unfused path supports only arbitrary mask. Setting attention mask from {attn_mask_type} to arbitray'
                        )
                        self.transformer_layer_spec.submodules.self_attention.params[
                            'attn_mask_type'
                        ] = AttnMaskType.arbitrary
                    attn_mask_dimensions = "b1ss"
            # For TE < 1.7 we only support unfused attention with b1ss and padding mask
            else:
                attn_mask_dimensions = "b1ss"
                assert not (attention_backend in [AttnBackend.flash, AttnBackend.fused]), (
                    "Flash and fused attention is not supported with transformer engine version "
                    "< 1.7. Set --attention-backend to unfused or leave it to be default (auto) or upgrade transformer engine >= 1.7"
                )

        return attn_mask_dimensions

    def bert_extended_attention_mask(self, attention_mask: Tensor) -> Tensor:
        """Creates the extended attention mask

        Converts the attention mask of dimension
        [batch size, 1, seq len] to [batch size, 1, seq len, seq len]
        or [batch size, 1, 1, seq_len] and makes it binary

        Args:
            attention_mask (Tensor): The input attention mask

        Returns:
            Tensor: The extended binary attention mask
        """
        # We create a 3D attention mask from a 2D tensor mask.
        if self.attn_mask_dimensions == "b1ss":
            # [b, 1, s]
            attention_mask_b1s = attention_mask.unsqueeze(1)
            # [b, s, 1]
            attention_mask_bs1 = attention_mask.unsqueeze(2)
            # [b, s, s]
            attention_mask_bss = attention_mask_b1s * attention_mask_bs1
            # [b, 1, s, s]
            extended_attention_mask = attention_mask_bss.unsqueeze(1)
        else:
            # [b, 1, 1, s]
            extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)

        # Convert attention mask to binary:
        extended_attention_mask = extended_attention_mask < 0.5

        return extended_attention_mask

    def bert_position_ids(
        self, token_ids: Tensor, packed_seq_params: PackedSeqParams | None = None
    ) -> Tensor:
        """Position ids for bert model"""
        if packed_seq_params is not None:
            _, physical_cu_seqlens = self._get_packed_cu_seqlens(token_ids, packed_seq_params)
            if self._get_packed_cp_size(packed_seq_params) > 1:
                raise ValueError(
                    'position_ids must be provided for packed BERT input with context parallelism'
                )

            total_tokens = token_ids.size(1)
            segment_lengths = self._get_packed_segment_lengths(physical_cu_seqlens, total_tokens)
            seq_starts = torch.repeat_interleave(
                physical_cu_seqlens, segment_lengths, output_size=total_tokens
            )
            token_positions = torch.arange(total_tokens, dtype=torch.long, device=token_ids.device)
            position_ids = token_positions - seq_starts
            # Trailing buffer padding (and alignment padding) can extend past a segment's real
            # length; those tokens are masked out, but their positions must stay inside the
            # learned position embedding table.
            position_ids = position_ids.clamp(max=self.max_sequence_length - 1)
            return position_ids.unsqueeze(0)

        # Create position ids
        seq_length = token_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=token_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(token_ids)

        return position_ids

    def _get_packed_cu_seqlens(
        self, token_ids: Tensor, packed_seq_params: PackedSeqParams
    ) -> tuple[Tensor, Tensor]:
        """Validate packed input metadata and return logical and physical boundaries."""
        if token_ids.size(0) != 1:
            raise ValueError('Packed BERT input should use dummy batch size 1')
        if packed_seq_params.cu_seqlens_q is None:
            raise ValueError(
                'packed_seq_params.cu_seqlens_q must be provided for packed BERT input'
            )

        cu_seqlens = packed_seq_params.cu_seqlens_q.to(device=token_ids.device, dtype=torch.long)
        physical_cu_seqlens = self._get_packed_physical_cu_seqlens(
            packed_seq_params, token_ids.device
        )
        if cu_seqlens.dim() != 1 or cu_seqlens.numel() < 2:
            raise ValueError('packed_seq_params.cu_seqlens_q must be a 1D tensor')
        if physical_cu_seqlens.dim() != 1 or physical_cu_seqlens.numel() != cu_seqlens.numel():
            raise ValueError('packed_seq_params.cu_seqlens_q_padded must match cu_seqlens_q')

        # Reading cumulative lengths that live on the accelerator would force a
        # device-to-host synchronization on every forward and is illegal during CUDA graph
        # capture, so metadata is only validated while it is still on the host.
        if physical_cu_seqlens.device.type == 'cpu':
            cu_seqlens_values = cu_seqlens.tolist()
            physical_cu_seqlens_values = physical_cu_seqlens.tolist()
            if cu_seqlens_values[0] != 0 or physical_cu_seqlens_values[0] != 0:
                raise ValueError('packed sequence cumulative lengths must start at 0')
            if any(
                end < start for start, end in zip(cu_seqlens_values[:-1], cu_seqlens_values[1:])
            ) or any(
                end < start
                for start, end in zip(
                    physical_cu_seqlens_values[:-1], physical_cu_seqlens_values[1:]
                )
            ):
                raise ValueError(
                    'packed sequence cumulative lengths must be monotonically increasing'
                )
            if self._get_packed_cp_size(packed_seq_params) == 1 and physical_cu_seqlens_values[
                -1
            ] > token_ids.size(1):
                raise ValueError(
                    'packed physical cumulative lengths must not exceed the packed sequence length'
                )

        return cu_seqlens, physical_cu_seqlens

    @staticmethod
    def _get_packed_physical_cu_seqlens(
        packed_seq_params: PackedSeqParams, device: torch.device
    ) -> Tensor:
        """Return the boundaries of the physical (padded) packed token buffer."""
        cu_seqlens = (
            packed_seq_params.cu_seqlens_q_padded
            if packed_seq_params.cu_seqlens_q_padded is not None
            else packed_seq_params.cu_seqlens_q
        )
        return cu_seqlens.to(device=device, dtype=torch.long)

    @staticmethod
    def _get_packed_segment_lengths(physical_cu_seqlens: Tensor, total_tokens: int) -> Tensor:
        """Split the physical token buffer into per-sequence segments.

        Tokens beyond the last padded sequence are returned as one extra trailing segment,
        matching :meth:`PackedSeqParams.__post_init__`. The trailing segment is empty when
        the buffer ends exactly at the last padded boundary.
        """
        boundaries = torch.cat(
            [
                physical_cu_seqlens,
                torch.tensor(
                    [total_tokens],
                    dtype=physical_cu_seqlens.dtype,
                    device=physical_cu_seqlens.device,
                ),
            ]
        )
        return (boundaries[1:] - boundaries[:-1]).clamp(min=0)

    def _packed_mean_pooled_embeddings(
        self, hidden_states: Tensor, packed_seq_params: PackedSeqParams
    ) -> Tensor:
        """Mean-pool the interior tokens of every sequence in a packed buffer.

        Mirrors the dense ``return_embeddings`` path, which averages ``embedding[1 : mask - 1]``
        per sample, but derives the per-sequence spans from the cumulative sequence lengths.
        Padding tokens are excluded because the logical lengths bound the interior mask.
        """
        physical_cu_seqlens = self._get_packed_physical_cu_seqlens(
            packed_seq_params, hidden_states.device
        )
        total_tokens = hidden_states.size(0)
        num_sequences = physical_cu_seqlens.numel() - 1
        segment_lengths = self._get_packed_segment_lengths(physical_cu_seqlens, total_tokens)
        segment_ids = torch.repeat_interleave(
            torch.arange(segment_lengths.numel(), device=hidden_states.device),
            segment_lengths,
            output_size=total_tokens,
        )
        positions = torch.arange(
            total_tokens, device=hidden_states.device
        ) - physical_cu_seqlens.index_select(0, segment_ids)

        cu_seqlens = packed_seq_params.cu_seqlens_q.to(
            device=hidden_states.device, dtype=torch.long
        )
        # The trailing segment holds tokens past the last sequence, so its length is zero.
        sequence_lengths = torch.cat(
            [
                cu_seqlens[1:] - cu_seqlens[:-1],
                torch.zeros(1, dtype=torch.long, device=hidden_states.device),
            ]
        )
        interior_mask = (positions > 0) & (
            positions < sequence_lengths.index_select(0, segment_ids) - 1
        )

        embeddings = hidden_states[:, 0, :].float()
        output = torch.zeros(
            (segment_lengths.numel(), embeddings.size(1)),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        output.index_add_(0, segment_ids, embeddings * interior_mask.unsqueeze(1))
        counts = torch.zeros(
            segment_lengths.numel(), dtype=torch.float32, device=hidden_states.device
        )
        counts.index_add_(0, segment_ids, interior_mask.float())
        return (output / counts.clamp_min(1).unsqueeze(1))[:num_sequences]

    def _get_packed_cp_size(self, packed_seq_params: PackedSeqParams) -> int:
        """Return the effective context-parallel size for packed input."""
        if packed_seq_params.cp_group is not None:
            return get_pg_size(packed_seq_params.cp_group)
        if packed_seq_params.local_cp_size is not None:
            return packed_seq_params.local_cp_size
        return get_pg_size(self.cp_group)

    def set_input_tensor(self, input_tensor: Tensor) -> None:
        """Sets input tensor to the model.

        See megatron.model.transformer.set_input_tensor()

        Args:
            input_tensor (Tensor): Sets the input tensor for the model.
        """
        # This is usually handled in schedules.py but some inference code still
        # gives us non-lists or None
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]

        assert len(input_tensor) == 1, 'input_tensor should only be length 1 for gpt/bert'
        self.encoder.set_input_tensor(input_tensor[0])

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        tokentype_ids: Tensor = None,
        lm_labels: Tensor = None,
        inference_context=None,
        packed_seq_params: PackedSeqParams | None = None,
        *,
        position_ids: Tensor = None,
        inference_params: Optional[BaseInferenceContext] = None,
    ):
        """Forward function of BERT model

        Forward function of the BERT Model This function passes the input tensors
        through the embedding layer, and then the encoder and finally into the post
        processing layer (optional).

        It either returns the Loss values if labels are given  or the final hidden units
        """

        inference_context = deprecate_inference_params(inference_context, inference_params)

        if packed_seq_params is None:
            if attention_mask is None:
                raise ValueError('attention_mask must be provided when packed_seq_params is None')
            extended_attention_mask = self.bert_extended_attention_mask(attention_mask)
        else:
            if packed_seq_params.qkv_format != 'thd':
                raise ValueError("BERT packed sequence support requires qkv_format='thd'")
            if attention_mask is not None:
                raise ValueError('attention_mask must be None when using packed BERT input')
            if (
                self.post_process
                and (self.add_binary_head or self.return_embeddings)
                and self._get_packed_cp_size(packed_seq_params) > 1
            ):
                raise ValueError(
                    'Packed BERT binary-head and embedding post-processing do not support '
                    'context parallelism'
                )
            if self.post_process and self.return_embeddings and self.config.sequence_parallel:
                raise ValueError(
                    'Packed BERT embedding post-processing does not support sequence parallelism'
                )
            extended_attention_mask = None

        # Encoder embedding.
        if self.pre_process:
            if position_ids is None:
                position_ids = self.bert_position_ids(input_ids, packed_seq_params)
            else:
                if packed_seq_params is not None:
                    self._get_packed_cu_seqlens(input_ids, packed_seq_params)
                if position_ids.shape != input_ids.shape:
                    raise ValueError('position_ids must have the same shape as input_ids')
            encoder_input = self.embedding(
                input_ids=input_ids, position_ids=position_ids, tokentype_ids=tokentype_ids
            )
        else:
            # intermediate stage of pipeline
            # encoder will get hidden_states from encoder.input_tensor
            encoder_input = None

        # Rotary positional embeddings (Why not move this into BERT/GPTEmberdding ?)
        rotary_pos_emb = None
        if self.position_embedding_type == 'rope':
            rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                inference_context, self.encoder, encoder_input, self.config, packed_seq_params
            )
            rotary_pos_emb = self.rotary_pos_emb(
                rotary_seq_len,
                packed_seq=packed_seq_params is not None and packed_seq_params.qkv_format == 'thd',
                cp_group=packed_seq_params.cp_group if packed_seq_params is not None else None,
            )

        # Run encoder.
        hidden_states = self.encoder(
            hidden_states=encoder_input,
            attention_mask=extended_attention_mask,
            inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
        )
        if not self.post_process:
            return hidden_states

        if self.add_binary_head:
            if packed_seq_params is None:
                pooled_output = self.pooler(hidden_states, 0)
            else:
                sequence_starts = self._get_packed_physical_cu_seqlens(
                    packed_seq_params, hidden_states.device
                )[:-1]
                pooled_output = self.pooler(hidden_states, sequence_starts).squeeze(1)
        else:
            pooled_output = None  # for pylint.

        if self.return_embeddings:
            if packed_seq_params is not None:
                return self._packed_mean_pooled_embeddings(hidden_states, packed_seq_params)

            embeddings = torch.transpose(hidden_states, 0, 1)
            masks = torch.sum(attention_mask, dim=1)
            # Collect masked embeddings.
            output = torch.zeros(
                size=(embeddings.shape[0], embeddings.shape[2]),
                dtype=torch.float32,
                device=torch.cuda.current_device(),
            )
            for i, (embedding, mask) in enumerate(zip(embeddings, masks)):
                output[i, :] = torch.mean(embedding[1 : mask - 1], dim=0)
            return output

        # logits and loss
        output_weight = None
        if self.share_embeddings_and_output_weights:
            output_weight = self.shared_embedding_or_output_weight()

        hidden_states_after_lm_head = (
            self.lm_head(hidden_states=hidden_states) if self.lm_head is not None else hidden_states
        )
        logits, _ = self.output_layer(hidden_states_after_lm_head, weight=output_weight)

        binary_logits = None
        if self.binary_head is not None:
            binary_logits = self.binary_head(pooled_output)

        if lm_labels is None:
            # [s b h] => [b s h]
            return logits.transpose(0, 1).contiguous(), binary_logits

        loss = self.compute_language_model_loss(lm_labels, logits)

        return loss, binary_logits
