# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""LatentRecurrentBlock: the [Input] -> [Recurrent x K] -> [Output] decoder.

Backend-agnostic: the three sub-blocks are pre-built stacks (``HybridStack`` in
practice) that are only called through the standard ``(hidden_states, attention_mask,
...)`` forward interface. The recurrent sub-block is called K times with shared
weights; autograd sums the gradients across the K calls.
"""

from contextlib import nullcontext
from typing import Optional, Union

import torch
import torch.nn as nn
from torch import Tensor

from megatron.core import parallel_state
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.layer_interface import AuxInputs, LayerAuxOutputs, LayerOutput
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.utils import sharded_state_dict_default
from megatron.core.utils import WrappedTensor, deprecate_inference_params, make_viewless_tensor

from .adapters import create_input_transform, create_output_transform
from .latent_recurrent_config import LatentRecurrentConfig
from .latent_recurrent_utils import get_initial_state, sample_n_loops
from .recurrent_inference_context import StaticRecurrentInferenceContext


def _current_training_iteration() -> int:
    """Read the same iteration the trainer restores on checkpoint resume."""
    from megatron.training import get_train_state

    state = get_train_state()
    return state.iteration if state is not None else 0


class LatentRecurrentBlock(MegatronModule):
    """Decoder block with [Input] -> [Recurrent x K] -> [Output] structure.

    Args:
        config: TransformerConfig (hidden size, norm settings, parallelism flags).
        recurrence_config: LatentRecurrentConfig with the block split and loop policy.
        input_block: Stack run once before the loop (None if n_input_layers == 0).
        recurrent_block: Stack run K times with shared weights (required).
        output_block: Stack run once after the loop (None if n_output_layers == 0).
        pre_process: Whether this is the first pipeline stage.
        post_process: Whether this is the last pipeline stage.
        post_layer_norm: Whether to apply the final norm when there is no output block.
        pg_collection: Process groups.
    """

    def __init__(
        self,
        config: TransformerConfig,
        recurrence_config: LatentRecurrentConfig,
        input_block: Optional[MegatronModule] = None,
        recurrent_block: MegatronModule = None,
        output_block: Optional[MegatronModule] = None,
        pre_process: bool = True,
        post_process: bool = True,
        post_layer_norm: bool = True,
        pg_collection: ProcessGroupCollection = None,
    ) -> None:
        super().__init__(config=config)
        assert recurrent_block is not None, "recurrent_block is required"
        assert pg_collection is not None, "pg_collection must be provided for LatentRecurrentBlock"
        # The loop needs every recurrent layer on one pipeline stage; each sub-block has a
        # unique pp_layer_offset so layer numbers are globally unique (FP8 contexts,
        # inference cache keys, flat checkpoint indices).
        assert pg_collection.pp.size() == 1, (
            "LatentRecurrentBlock requires pipeline_model_parallel_size == 1: all recurrent "
            "layers must be on the same pipeline stage."
        )
        if config.wide_residual is not None:
            raise NotImplementedError(
                "LatentRecurrentBlock does not support wide residual streams yet: each "
                "HybridStack sub-block expands the stream at its own entry and reads it out at "
                "its own exit, and the loop-state transforms assume a single stream."
            )
        if config.moe_shortcut_connection:
            raise NotImplementedError(
                "LatentRecurrentBlock does not support MoE shortcut blocks: a shortcut pair "
                "could straddle the input/recurrent/output block boundaries."
            )

        self.recurrence_config = recurrence_config
        self.input_block = input_block
        self.recurrent_block = recurrent_block
        self.output_block = output_block
        self.pre_process = pre_process
        self.post_process = post_process
        self.post_layer_norm = post_layer_norm
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp

        # Pipeline protocol + rotary_pos_emb.get_rotary_seq_len() read decoder.input_tensor.
        self.input_tensor = None

        # Bookkeeping fields other Megatron code reads off ``model.decoder``.
        self.num_layers_per_pipeline_rank = recurrence_config.total_layers
        # Flattened, indexable view of all physical layers (set_current_microbatch, CUDA graph
        # discovery, qk-clip). A plain list so the layers stay registered under their blocks.
        self.layers = [
            layer
            for block in (input_block, recurrent_block, output_block)
            if block is not None
            for layer in block.layers
        ]

        dim = config.hidden_size
        self.input_transform = create_input_transform(
            recurrence_config.input_transform, dim, sequence_parallel=config.sequence_parallel
        )
        self.output_transform = create_output_transform(
            recurrence_config.output_transform,
            dim,
            sequence_parallel=config.sequence_parallel,
            initial_base_alpha_raw=recurrence_config.initial_base_alpha_raw,
        )

        # Learned initial state. Wrapped in a Module so sharded_state_dict (named_children)
        # picks it up; bare nn.Parameters would be dropped from distributed checkpoints.
        self.state_init_module = None
        if recurrence_config.initial_state == "learned_init":
            self.state_init_module = nn.Module()
            self.state_init_module.param = nn.Parameter(torch.zeros(dim))
            setattr(self.state_init_module.param, "sequence_parallel", config.sequence_parallel)
        self.state_projection = None
        if recurrence_config.initial_state == "learned_projection":
            self.state_projection = nn.Linear(dim, dim)
            for parameter in self.state_projection.parameters():
                setattr(parameter, "sequence_parallel", config.sequence_parallel)

        # Final norm when there is no output block to own it.
        if output_block is None and self.post_process and self.post_layer_norm:
            self.final_norm = TENorm(
                config=self.config,
                hidden_size=self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
            )

    # ------------------------------------------------------------------ compat surface

    @property
    def layer_type_list(self) -> list[str]:
        """Layer symbols across the three sub-blocks, in execution order."""
        return [
            symbol
            for block in (self.input_block, self.recurrent_block, self.output_block)
            if block is not None
            for symbol in block.layer_type_list
        ]

    def physical_layers(self) -> tuple[nn.Module, ...]:
        """Physical layers across the three sub-blocks, in execution order (each once)."""
        return tuple(
            layer
            for block in (self.input_block, self.recurrent_block, self.output_block)
            if block is not None
            for layer in block.physical_layers()
        )

    def mamba_state_shapes_per_request(self):
        """Delegate recurrent-state shape discovery to the first sub-block that has one."""
        for block in (self.input_block, self.recurrent_block, self.output_block):
            if block is None:
                continue
            shapes = block.mamba_state_shapes_per_request()
            if shapes is not None:
                return shapes
        return None

    def set_input_tensor(self, input_tensor: Tensor):
        """Pipeline-parallel protocol: input comes from communication, not forward()."""
        self.input_tensor = input_tensor

    # ------------------------------------------------------------------ loop policy

    def _sample_n_loops(self) -> int:
        step = _current_training_iteration()
        # Different microbatches within one gradient-accumulation step may draw different k.
        micro_id = getattr(self.recurrent_block.layers[0], 'current_microbatch', 0) or 0
        dp_rank, dp_world_size = None, 1
        rc = self.recurrence_config
        if rc.independent_rank_sampling or rc.rank_loop_override_fraction > 0:
            # Under expert parallelism the recurrent block issues per-loop expert all-to-alls
            # over the EP group; the loop count may only vary across expert-DP replicas.
            if parallel_state.get_expert_model_parallel_world_size() > 1:
                dp_rank = parallel_state.get_expert_data_parallel_rank()
                dp_world_size = parallel_state.get_expert_data_parallel_world_size()
            else:
                dp_rank = parallel_state.get_data_parallel_rank()
                dp_world_size = parallel_state.get_data_parallel_world_size()
        return sample_n_loops(
            rc,
            self.training,
            step=step,
            micro_id=micro_id,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
        )

    # ------------------------------------------------------------------ forward

    def forward_interface(self, hidden_states, aux_inputs: AuxInputs) -> LayerOutput:
        """Adapt the hybrid decoder inputs to the recurrent sub-stacks."""
        output = self(
            hidden_states=hidden_states,
            attention_mask=aux_inputs.attention_mask,
            inference_context=aux_inputs.inference_context,
            rotary_pos_emb=aux_inputs.rotary.pos_emb,
            packed_seq_params=aux_inputs.packed_seq_params,
            padding_mask=aux_inputs.padding_mask,
            packed_seq_params_by_layout=aux_inputs.cp_layout.packed_seq_params_by_layout,
            cp_layout_plan=aux_inputs.cp_layout.plan,
            padding_mask_by_layout=aux_inputs.cp_layout.padding_mask_by_layout,
            input_ids=aux_inputs.input_ids,
        )
        return output, LayerAuxOutputs()

    def forward(
        self,
        hidden_states: Union[Tensor, WrappedTensor],
        attention_mask: Tensor,
        inference_context: Optional[BaseInferenceContext] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        padding_mask=None,
        packed_seq_params_by_layout=None,
        cp_layout_plan=None,
        padding_mask_by_layout=None,
        input_ids=None,
    ) -> Tensor:
        """Run input block, K recurrent loops, and output block.

        Extra keyword arguments mirror ``HybridStack.forward`` and are passed through to
        every sub-block call.
        """
        inference_context = deprecate_inference_params(inference_context, inference_params)

        if not self.pre_process:
            hidden_states = self.input_tensor
        if isinstance(hidden_states, WrappedTensor):
            hidden_states = hidden_states.unwrap()

        block_kwargs = dict(
            attention_mask=attention_mask,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
            padding_mask=padding_mask,
            packed_seq_params_by_layout=packed_seq_params_by_layout,
            cp_layout_plan=cp_layout_plan,
            padding_mask_by_layout=padding_mask_by_layout,
            input_ids=input_ids,
        )

        n_loops = self._sample_n_loops()
        n_input_layers = self.recurrence_config.n_input_layers
        n_recurrent_layers = self.recurrence_config.n_recurrent_layers

        # --- Input block (uses the parent inference context: lowest key range) ---
        if self.input_block is not None:
            hidden_states = self.input_block(
                hidden_states, inference_context=inference_context, **block_kwargs
            )
        input_h = hidden_states

        # --- Recurrence loop ---
        state = get_initial_state(
            input_h,
            self.recurrence_config,
            state_init=self.state_init_module.param if self.state_init_module is not None else None,
            state_projection=self.state_projection,
        )

        truncation_depth = self.recurrence_config.truncation_depth
        if truncation_depth is None or truncation_depth >= n_loops:
            grad_start_loop = 0
        else:
            grad_start_loop = n_loops - truncation_depth

        if inference_context is not None and inference_context.sequence_len_offset == 0:
            # New prefill: evict the recurrent block's per-loop cache entries. The mixers
            # cache a single batch size per instance but are called K times under K keys,
            # so stale entries from a previous batch shape would be reused by loops >= 1.
            parent_dict = inference_context.key_value_memory_dict
            rec_start = n_input_layers
            rec_end = n_input_layers + n_loops * n_recurrent_layers
            for key in [k for k in parent_dict if isinstance(k, int) and rec_start < k <= rec_end]:
                del parent_dict[key]

        for loop_idx in range(n_loops):
            ctx = torch.no_grad() if loop_idx < grad_start_loop else nullcontext()
            with ctx:
                combined = self.input_transform(state, input_h)
                # Each loop iteration gets its own KV cache / recurrent state range.
                loop_ctx = (
                    StaticRecurrentInferenceContext(inference_context, loop_idx, n_recurrent_layers)
                    if inference_context is not None
                    else None
                )
                transformed = self.recurrent_block(
                    combined, inference_context=loop_ctx, **block_kwargs
                )
                state = self.output_transform(state, transformed, combined)

        # --- Output block ---
        if self.output_block is not None:
            output_ctx = (
                StaticRecurrentInferenceContext(
                    inference_context, 0, 0, base_offset=(n_loops - 1) * n_recurrent_layers
                )
                if inference_context is not None
                else None
            )
            hidden_states = self.output_block(state, inference_context=output_ctx, **block_kwargs)
        else:
            hidden_states = state
            if self.post_process and self.post_layer_norm:
                hidden_states = self.final_norm(hidden_states)

        return make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

    # ------------------------------------------------------------------ checkpointing

    def sharded_state_dict(
        self,
        prefix: str = '',
        sharded_offsets: Optional[tuple] = None,
        metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        """Flat checkpoint layout, compatible with a plain HybridModel of the same pattern.

            decoder.input_block.layers.0      -> decoder.layers.0
            decoder.recurrent_block.layers.0  -> decoder.layers.{n_input}
            decoder.output_block.layers.0     -> decoder.layers.{n_input + n_recurrent}
            decoder.output_block.final_norm   -> decoder.final_norm

        Only the ShardedTensor keys are remapped; the dict keys stay model-local so loading
        places tensors into the nested modules. Transforms and learned-state params keep
        their natural (new) keys.
        """
        sharded_offsets = sharded_offsets or ()
        sharded_state_dict = {}

        for block_name in ('input_block', 'recurrent_block', 'output_block'):
            block = getattr(self, block_name)
            if block is None:
                continue
            # One layer at a time: replace_prefix_for_sharding requires every entry to match.
            for local_idx, layer in enumerate(block.layers):
                global_layer_offset = layer.layer_number - 1  # layer_number is 1-based, global
                local_prefix = f'{prefix}{block_name}.layers.{local_idx}.'
                flat_prefix = f'{prefix}layers.{global_layer_offset}.'
                layer_sd = layer.sharded_state_dict(local_prefix, [], metadata)
                replace_prefix_for_sharding(layer_sd, local_prefix, flat_prefix)
                sharded_state_dict.update(layer_sd)

            for name, module in block.named_children():
                if name == 'layers':
                    continue
                child_prefix = f'{prefix}{block_name}.{name}.'
                child_sd = sharded_state_dict_default(
                    module, child_prefix, sharded_offsets, metadata, tp_group=self.tp_group
                )
                if name == 'final_norm':
                    replace_prefix_for_sharding(child_sd, child_prefix, f'{prefix}final_norm.')
                sharded_state_dict.update(child_sd)

        for name, module in self.named_children():
            if name in ('input_block', 'recurrent_block', 'output_block'):
                continue
            sharded_state_dict.update(
                sharded_state_dict_default(
                    module, f'{prefix}{name}.', sharded_offsets, metadata, tp_group=self.tp_group
                )
            )

        return sharded_state_dict
