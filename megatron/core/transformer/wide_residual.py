# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
"""Wide-residual parameters, connection policy, and model-boundary helpers."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import apply_prefix_mapping
from megatron.core.enums import Fp8Recipe
from megatron.core.fusions.wide_residual_shortcut import (
    PendingWideResidualWrites,
    fused_seam,
    install_columns,
)
from megatron.core.fusions.wide_residual_shortcut.api import resolve_handoff_formats
from megatron.core.fusions.wide_residual_shortcut.residual_replay import (
    column_slot,
    link_replay_intervals,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid.layers.residual_block import PlainResidual, ResidualBlock
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.residual_connection import (
    ResidualBranchInput,
    ResidualBranchOutput,
    ResidualConnection,
    ResidualConnectionOperation,
    ResidualConnectionState,
    ResidualStreamHandoff,
    build_residual_fusion_stack,
    residual_endpoints,
)
from megatron.core.transformer.residual_recompute import (
    ResidualStreamRecomputeContext,
    build_recompute_block_end_plan,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.streamwise_residual_ops import (
    streamwise_sigmoid_read,
    streamwise_sigmoid_writeback,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import ensure_params_ready, make_viewless_tensor

_MIN_CONTROLLER_NUMEL = 128


def _make_padded_vector(values: Tensor) -> nn.Parameter:
    """Create a parameter vector padded for small distributed-optimizer shards."""

    if values.ndim != 1:
        raise ValueError(f"Expected one-dimensional initial values, got {values.shape}.")
    if values.numel() >= _MIN_CONTROLLER_NUMEL:
        return nn.Parameter(values.clone())
    padded = torch.zeros(_MIN_CONTROLLER_NUMEL, dtype=values.dtype)
    padded[: values.numel()] = values
    return nn.Parameter(padded)


def _active_vector(param: Tensor, length: int) -> Tensor:
    """Return the active prefix of a potentially padded vector parameter."""

    return param[:length]


def _mark_residual_map_parameter(param: nn.Parameter, config: TransformerConfig) -> None:
    """Attach optimizer and TP-gradient metadata to a replicated residual map."""

    setattr(param, "is_residual_map_parameter", True)
    setattr(param, "use_muon", False)
    setattr(param, "sequence_parallel", config.sequence_parallel)


def _mark_replicated_tp_parameter(param: nn.Parameter, config: TransformerConfig) -> None:
    """Mark a replicated controller for the correct TP gradient reduction."""

    setattr(param, "allreduce", True)
    setattr(param, "tensor_model_parallel", False)
    setattr(param, "average_gradients_across_tp_domain", not config.sequence_parallel)


def _mark_retention_parameter(param: nn.Parameter, config: TransformerConfig) -> None:
    """Attach optimizer and TP-gradient metadata to a replicated retention parameter."""

    setattr(param, "is_wide_residual_retention_parameter", True)
    setattr(param, "sequence_parallel", config.sequence_parallel)
    _mark_replicated_tp_parameter(param, config)


class LearnedWideResidualRetention(nn.Module):
    """Bounded learned retention with one controller per full-width stream."""

    def __init__(
        self, config: TransformerConfig, layer_number: int, branch_name: str, *, num_streams: int
    ) -> None:
        super().__init__()
        if config.wide_residual is None:
            raise ValueError("LearnedWideResidualRetention requires wide_residual config.")
        wr = config.wide_residual
        if num_streams != wr.num_streams:
            raise ValueError(
                "Retention must define one controller per full-width stream, got "
                f"{num_streams} controllers for {wr.num_streams} streams."
            )
        self.layer_number = layer_number
        self.branch_name = branch_name
        self.num_streams = num_streams
        self.max_forget = wr.retention_max_forget
        forget_ratio = (1.0 - wr.retention_init) / self.max_forget
        initial_logit = math.log((1.0 - forget_ratio) / forget_ratio)
        self.retention_logit = _make_padded_vector(
            torch.full((num_streams,), initial_logit, dtype=torch.float32)
        )
        _mark_retention_parameter(self.retention_logit, config)

    def factors(self) -> Tensor:
        """Return one FP32 retention factor for every full-width stream."""

        logits = _active_vector(self.retention_logit, self.num_streams).float()
        return 1.0 - self.max_forget * torch.sigmoid(-logits)

    def forward(self, *, return_logits: bool = False) -> Tensor:
        """Return padded logits or materialized retention factors."""

        return self.retention_logit if return_logits else self.factors()


class StreamwiseSigmoidMap(nn.Module):
    """Positive scalar controller for each contiguous full-width stream."""

    def __init__(self, config: TransformerConfig, *, map_kind: Literal["read", "write"]) -> None:
        super().__init__()
        if config.wide_residual is None:
            raise ValueError("StreamwiseSigmoidMap requires wide_residual config.")
        wr = config.wide_residual

        self.map_kind = map_kind
        self.num_streams = wr.num_streams

        if map_kind == "read":
            initial_factor = 1.0 / self.num_streams
            initial_logit = math.log(initial_factor / (1.0 - initial_factor))
            initial_logits = torch.full((self.num_streams,), initial_logit, dtype=torch.float32)
        elif map_kind == "write":
            initial_logits = torch.linspace(
                -wr.streamwise_sigmoid_init_scale,
                wr.streamwise_sigmoid_init_scale,
                self.num_streams,
                dtype=torch.float32,
            )
        else:
            raise ValueError(f"Unsupported streamwise sigmoid map kind: {map_kind!r}.")

        self.logit = _make_padded_vector(initial_logits)
        _mark_residual_map_parameter(self.logit, config)
        _mark_replicated_tp_parameter(self.logit, config)

    def factors(self) -> Tensor:
        """Return one positive factor for every full-width residual stream."""

        factors = torch.sigmoid(_active_vector(self.logit, self.num_streams).float())
        if self.map_kind == "write":
            factors = 2.0 * factors
        return factors

    def forward(self, *, return_logits: bool = False) -> Tensor:
        """Return padded logits or one positive factor per full-width stream."""

        return self.logit if return_logits else self.factors()


class StreamwiseSigmoidWideResidualRead(nn.Module):
    """Learn an independent ordinary-width read from a wide residual stream."""

    def __init__(self, config: TransformerConfig, layer_number: int, branch_name: str) -> None:
        super().__init__()
        if config.wide_residual is None:
            raise ValueError("StreamwiseSigmoidWideResidualRead requires wide_residual config.")
        wr = config.wide_residual
        self.layer_number = layer_number
        self.branch_name = branch_name
        self.num_streams = wr.num_streams
        self.residual_stream_hidden_size = wr.num_streams * config.hidden_size
        self.branch_hidden_size = config.hidden_size
        self.branch_input_dtype = config.params_dtype
        self.read_map = StreamwiseSigmoidMap(config, map_kind="read")

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Read in branch precision; the operator fixes the output shape and dtype."""

        if hidden_states.shape[-1] != self.residual_stream_hidden_size:
            raise ValueError(
                "StreamwiseSigmoidWideResidualRead expected residual-stream hidden size "
                f"{self.residual_stream_hidden_size}, got {hidden_states.shape[-1]}."
            )
        return streamwise_sigmoid_read(
            hidden_states,
            self.read_map(return_logits=True),
            self.num_streams,
            output_dtype=self.branch_input_dtype,
        )


class StreamwiseSigmoidWideResidualConnection(ResidualConnection):
    """Streamwise residual maps restricted to a read or write at construction.

    Override ``_compute_read`` or ``_compute_write`` to customize arithmetic shared by
    eager execution and checkpoint replay. State or replay-policy changes belong in
    the corresponding eager and checkpoint methods.
    """

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        branch_name: str,
        pg_collection: ProcessGroupCollection | None = None,
        name: str | None = None,
        *,
        operation: ResidualConnectionOperation,
    ) -> None:
        del pg_collection, name
        if config.wide_residual is None:
            raise ValueError(
                "StreamwiseSigmoidWideResidualConnection requires wide_residual config."
            )
        wr = config.wide_residual
        super().__init__(
            residual_stream_hidden_size=wr.num_streams * config.hidden_size,
            branch_hidden_size=config.hidden_size,
            operation=operation,
        )
        self.layer_number = layer_number
        self.branch_name = branch_name
        self.num_streams = wr.num_streams
        if operation == "read":
            self.read_map = StreamwiseSigmoidMap(config, map_kind="read")
        else:
            self.write_map = StreamwiseSigmoidMap(config, map_kind="write")
        self.retention = (
            LearnedWideResidualRetention(
                config, layer_number, branch_name, num_streams=self.num_streams
            )
            if operation == "write" and wr.learned_retention
            else None
        )

    def _eager_read(
        self,
        hidden_states: Tensor,
        *,
        fp32_residual_connection: bool,
        branch_input_dtype: torch.dtype | None,
        execution_context: object | None,
    ) -> tuple[Tensor, ResidualConnectionState]:
        """Read in branch precision before promoting the carried residual."""

        del execution_context
        branch_input = self._compute_read(hidden_states, branch_input_dtype=branch_input_dtype)
        # Full-model FP32-residual inputs are normally already FP32. Preserve the defensive
        # promotion for direct low-precision inputs, after the read has consumed its input.
        residual_stream = hidden_states.float() if fp32_residual_connection else hidden_states
        return branch_input, (residual_stream,)

    def _compute_read(
        self, hidden_states: Tensor, *, branch_input_dtype: torch.dtype | None
    ) -> Tensor:
        """Compute the branch input for eager execution and checkpoint replay."""

        return streamwise_sigmoid_read(
            hidden_states,
            self.read_map(return_logits=True),
            self.num_streams,
            output_dtype=branch_input_dtype,
        )

    def _eager_write(
        self,
        branch_output: ResidualBranchOutput,
        state: ResidualConnectionState,
        *,
        dropout_probability: float,
        training: bool,
        execution_context: object | None,
    ) -> Tensor:
        del execution_context
        output, bias = branch_output if isinstance(branch_output, tuple) else (branch_output, None)
        return self._compute_write(
            output, bias, *state, dropout_probability=dropout_probability, training=training
        )

    def _compute_write(
        self,
        branch_update: Tensor,
        bias: Tensor | None,
        *state: Tensor,
        dropout_probability: float,
        training: bool,
    ) -> Tensor:
        """Compute the residual update for eager execution and checkpoint replay."""

        residual_stream = state[0]
        dropout_is_active = training and dropout_probability > 0.0
        defer_update_cast = (
            residual_stream.dtype == torch.float32
            and branch_update.dtype in (torch.bfloat16, torch.float16)
            and bias is None
            and not dropout_is_active
        )
        # Bias addition and active dropout currently run in residual precision. Only defer the
        # update cast when neither operation can observe its placement; the mixed-dtype Triton
        # write then performs the BF16/FP16 -> FP32 conversion while loading the update.
        if not defer_update_cast:
            branch_update = branch_update.to(dtype=residual_stream.dtype)
        if bias is not None:
            branch_update = branch_update + bias.to(
                device=branch_update.device, dtype=branch_update.dtype
            )
        branch_update = F.dropout(branch_update, p=dropout_probability, training=training)
        retention_logits = (
            self.retention(return_logits=True) if self.retention is not None else None
        )
        return streamwise_sigmoid_writeback(
            residual_stream,
            branch_update,
            self.write_map(return_logits=True),
            self.num_streams,
            retention_logits=retention_logits,
            retention_max_forget=(self.retention.max_forget if self.retention is not None else 0.0),
        )

    def _checkpoint_read(
        self,
        hidden_states: Tensor,
        context: ResidualStreamRecomputeContext,
        *,
        fp32_residual_connection: bool,
        branch_input_dtype: torch.dtype | None = None,
        execution_context: object | None,
    ) -> tuple[Tensor, ResidualConnectionState]:
        """Replay WR's read while retaining its incoming residual stream.

        Bind the requested branch-input dtype so eager execution and replay use the same dtype.
        Adapter hooks surround the outer module call, not this arithmetic reconstruction.
        """

        del execution_context

        branch_input = context.checkpoint(
            partial(self._compute_read, branch_input_dtype=branch_input_dtype), hidden_states
        )
        if not torch.is_tensor(branch_input):
            raise TypeError("Checkpointed residual read must return a tensor.")

        # This mirrors WR's defensive state promotion. Normal full-model
        # FP32-residual inputs are already FP32, making .float() an alias rather than a cast kernel;
        # direct/custom low-precision inputs still need the conversion to preserve replay state.
        residual_stream = hidden_states.float() if fp32_residual_connection else hidden_states
        return branch_input, (residual_stream,)

    def _checkpoint_write(
        self,
        branch_output: ResidualBranchOutput,
        state: ResidualConnectionState,
        context: ResidualStreamRecomputeContext,
        *,
        dropout_probability: float,
        training: bool,
        execution_context: object | None,
    ) -> Tensor:
        """Replay WR's whole write, whose output has independent storage."""

        del execution_context
        output, bias = branch_output if isinstance(branch_output, tuple) else (branch_output, None)
        hidden_states = context.checkpoint(
            partial(
                self._compute_write, dropout_probability=dropout_probability, training=training
            ),
            output,
            bias,
            *state,
        )
        if not torch.is_tensor(hidden_states):
            raise TypeError("Checkpointed residual write must return a tensor.")
        return hidden_states


_RESIDUAL_STATE_PREFIXES = tuple(
    (f"residual_{operation}{suffix}.{parameter}.", f"residual_connection{suffix}.{parameter}.")
    for suffix in ("", "_self_attn", "_mlp")
    for operation, parameter in (
        ("read", "read_map"),
        ("write", "write_map"),
        ("write", "retention"),
    )
)


def load_residual_state(
    module, state_dict, prefix, local_metadata, strict, missing, unexpected, errors
):
    """Accept existing residual model keys with strict loading."""
    # Mirror the sharded key mapping for plain checkpoints. A standalone norm moves
    # as a whole, while a projection keeps everything except its norm weight.
    spec = getattr(module, "submodules_config", module)
    mappings = list(_RESIDUAL_STATE_PREFIXES)
    for fused, original in getattr(spec, "sharded_state_dict_keys_map", {}).items():
        if isinstance(getattr(module, fused.partition(".")[0], None), WriteReadNorm):
            mappings.append((fused, original))
    for key in list(state_dict):
        for current, legacy in mappings:
            if key.startswith(prefix + legacy):
                state_dict[prefix + current + key[len(prefix + legacy) :]] = state_dict.pop(key)
                break


def has_combined_residual_keys(checkpoint_keys) -> bool:
    """Whether a distributed checkpoint stores each residual branch as one combined module.

    Such checkpoints key the read map, write map and retention of a branch under
    residual_connection{suffix} rather than residual_read{suffix} / residual_write{suffix}.

    Args:
        checkpoint_keys: ShardedTensor keys of the checkpoint, e.g.
            dist_checkpointing.load_tensors_metadata(checkpoint_dir).keys().
    """
    combined_prefixes = tuple(combined for _, combined in _RESIDUAL_STATE_PREFIXES)
    return any(
        key.startswith(combined) or f".{combined}" in key
        for key in checkpoint_keys
        for combined in combined_prefixes
    )


def apply_combined_residual_keys(
    sharded_state_dict: ShardedStateDict, prefix: str, metadata: dict | None
) -> None:
    """Address a layer's residual tensors by their combined residual_connection{suffix} keys.

    The loader sets metadata['combined_residual_keys'] for checkpoints that store each residual
    branch as one combined module; other checkpoints keep the residual_read{suffix} /
    residual_write{suffix} keys.

    Args:
        sharded_state_dict: The layer's sharded state dict, renamed in place.
        prefix: The layer's state dict prefix.
        metadata: Sharded state dict metadata from the checkpoint load, or None.
    """
    if not metadata or not metadata.get("combined_residual_keys"):
        return
    apply_prefix_mapping(
        sharded_state_dict,
        {f"{prefix}{split}": f"{prefix}{combined}" for split, combined in _RESIDUAL_STATE_PREFIXES},
    )


class StreamwiseSigmoidResidualReadout(nn.Module):
    """Learned streamwise readout from D' to D before final normalization."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if config.wide_residual is None:
            raise ValueError("StreamwiseSigmoidResidualReadout requires wide_residual config.")
        wr = config.wide_residual
        self.input_hidden_size = wr.num_streams * config.hidden_size
        self.output_hidden_size = config.hidden_size
        self.exit_map = StreamwiseSigmoidMap(config, map_kind="read")

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Mix the full-width streams into one backbone-width activation."""

        if hidden_states.shape[-1] != self.input_hidden_size:
            raise ValueError(
                "Streamwise sigmoid readout expected hidden size "
                f"{self.input_hidden_size}, got {hidden_states.shape[-1]}."
            )
        return streamwise_sigmoid_read(
            hidden_states, self.exit_map(return_logits=True), self.exit_map.num_streams
        )


def build_wide_residual_readout(
    config: TransformerConfig,
) -> StreamwiseSigmoidResidualReadout | None:
    """Build the streamwise model-boundary readout when wide residuals are enabled."""

    if config.wide_residual is None:
        return None
    return StreamwiseSigmoidResidualReadout(config)


def expand_wide_residual_stream(hidden_states: Tensor, num_streams: int) -> Tensor:
    """Replicate an ordinary-width activation into contiguous residual streams."""

    if num_streams <= 1:
        raise ValueError(f"num_streams must be greater than one, got {num_streams}.")
    repeat_shape = [1] * hidden_states.ndim
    repeat_shape[-1] = num_streams
    return hidden_states.repeat(*repeat_shape)


def wide_residual_recompute_enabled(config: TransformerConfig, training: bool) -> bool:
    """Return whether selective residual-stream replay is active for this forward."""

    return bool(
        training
        and torch.is_grad_enabled()
        and not config.moe_shortcut_wide_residual_norm_fusion
        and config.recompute_granularity == "selective"
        and config.recompute_modules is not None
        and "residual_stream" in config.recompute_modules
    )


class WriteReadNorm(StreamwiseSigmoidWideResidualConnection):
    """Apply a deferred write, streamwise read and RMSNorm in one kernel.

    Consumers that use the same format share a normalized operand. A shortcut block
    can apply both reads early and hand the compute layer its completed read result.
    """

    update_formats: tuple | None = None
    compact_grad_scales_for_tp = False

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        branch_name: str,
        operation: ResidualConnectionOperation = "read",
        *,
        handoff: ResidualStreamHandoff | None = None,
        norm_spec=None,
    ) -> None:
        if operation != "read":
            raise ValueError(f"WriteReadNorm is a read connection, got operation={operation!r}")
        super().__init__(config, layer_number, branch_name, operation=operation)
        self.norm = None
        if norm_spec is not None:
            # The original norm owns its weight and checkpoint state. Only its math is fused.
            self.norm = norm_spec(
                config=config, hidden_size=config.hidden_size, eps=config.layernorm_epsilon
            )
        else:
            # A norm split from a projection contributes just its weight.
            device = "cpu" if config.use_cpu_initialization else torch.cuda.current_device()
            self.weight = nn.Parameter(
                torch.ones(config.hidden_size, dtype=config.params_dtype, device=device)
            )
            setattr(self.weight, "sequence_parallel", config.sequence_parallel)
            self.weight.is_rmsnorm_weight = True
        self.fp32_residual_connection = config.fp32_residual_connection
        self.eps = config.layernorm_epsilon
        self.fuse_wgrad_accumulation = config.gradient_accumulation_fusion
        self.output_format = "bf16"
        self.return_two_outputs = False
        self.handoff = handoff
        self._producer_binding = self._consumer_binding = None

    def finish_init(self, quantization_config=None):
        """Bind formats after the producer and consumer GEMMs received their precision recipes."""
        if self._consumer_binding is None:
            return
        if self._producer_binding is not None:
            self.link_producers(*self._producer_binding)
        self.link_consumers(*self._consumer_binding)
        self._producer_binding = self._consumer_binding = None

    @staticmethod
    def _gemm_format(stack_config, linear, layer, *, output_grad=False) -> tuple[str, bool]:
        """Resolve the input activation (or output gradient) format and whether it uses TE MXFP8."""
        from megatron.core.extensions.transformer_engine import TELinear
        from megatron.core.fp8_utils import is_first_last_bf16_layer
        from megatron.core.quantization.utils import (
            is_custom_recipe_selected,
            is_quantization_enabled,
        )
        from megatron.core.ssm.kda_layer_config import KDALayerConfig
        from megatron.core.tensor_parallel.inference_layers import (
            InferenceColumnParallelLinear,
            InferenceLinear,
        )

        if not isinstance(linear, TELinear):
            return "bf16", False

        if (
            not output_grad
            and stack_config.transformer_impl == "inference_optimized"
            and isinstance(linear, (InferenceLinear, InferenceColumnParallelLinear))
        ):
            from megatron.core.inference.quantization.utils import _has_mxfp8_storage

            # TP column projections gather BF16 before their inference GEMM.
            local = isinstance(linear, InferenceLinear) or linear.tp_size == 1
            uses_mxfp8 = (
                local
                and stack_config.fp8_recipe == Fp8Recipe.mxfp8
                and _has_mxfp8_storage(linear.weight)
            )
            return ("mxfp8" if uses_mxfp8 else "bf16"), False

        # Match the autocast context selected by HybridStack.forward.
        config = layer.config
        if isinstance(config, KDALayerConfig) and config.kda_disable_fp8:
            layer_recipe = None
        elif stack_config.fp8 and stack_config.fp8_recipe == Fp8Recipe.delayed:
            layer_recipe = Fp8Recipe.delayed
        elif is_first_last_bf16_layer(config, layer.layer_number - 1):
            layer_recipe = None
        elif is_quantization_enabled(stack_config) and is_custom_recipe_selected(config):
            # A custom recipe runs the layer under a quantized autocast, so module overrides
            # follow override_quantized_autocast. Only its factory knows each GEMM's format,
            # so without an override the seam stays BF16.
            layer_recipe = Fp8Recipe.custom
        elif stack_config.fp8 and config.fp8:
            layer_recipe = config.fp8_recipe
        elif not stack_config.fp8 and stack_config.fp4 and config.fp4:
            layer_recipe = config.fp4_recipe
        else:
            layer_recipe = None

        # A module can override the enclosing autocast context.
        params = getattr(linear, "te_quant_params", None)
        override = getattr(params, "training_recipe", None)
        if override is not None and (
            override.override_quantized_autocast
            if layer_recipe
            else override.override_nonquantized_autocast
        ):
            uses_mxfp8 = (
                override.fp8_quantization_recipe == Fp8Recipe.mxfp8
                and override.fp4_quantization_recipe is None
                and not override.recipe_attrs
            )
            fp8_format = override.fp8_format
            recipe_attrs = override.recipe_attrs
        else:
            uses_mxfp8 = layer_recipe == Fp8Recipe.mxfp8
            fp8_format = config.fp8
            recipe_attrs = config.fp8_recipe_attrs

        if not uses_mxfp8:
            return "bf16", False

        from transformer_engine.common.recipe import MXFP8BlockScaling

        # A TE backward override can require BF16 operands even on the forward pass.
        default_backward = getattr(MXFP8BlockScaling, "backward_override", None)
        backward_override = (recipe_attrs or {}).get("backward_override", default_backward)
        # The seam binds one format for both training and evaluation.
        shared_recipe = override is None or params.evaluation_recipe in (None, override)
        can_handoff = (
            shared_recipe
            and backward_override is None
            and (not output_grad or fp8_format == "e4m3")
        )
        if (
            can_handoff
            and override is not None
            and config.moe_shortcut_wide_residual_norm_fusion
            and not (config.fp8 and config.fp8_recipe == Fp8Recipe.mxfp8)
        ):
            # An override can opt in on a BF16 stack, after initial config validation.
            config.validate_shortcut_fusion(mxfp8=True)
        return ("mxfp8", True) if can_handoff else ("bf16", False)

    def link_consumers(self, consumers, layer, stack_config) -> None:
        """Bind the seam output to the consumer GEMMs at construction."""
        from megatron.core.ssm.mamba_mixer import MambaMixer

        if not 1 <= len(consumers) <= 2:
            raise RuntimeError("a fused read feeds one or two linked consumers")
        formats = []
        self.requires_aligned_rows = False
        self.compact_scales_for_tp = False
        for linear in consumers:
            fmt, te_mxfp8 = self._gemm_format(stack_config, linear, layer)
            if te_mxfp8:
                mixer = getattr(layer, "mixer", None)
                if isinstance(mixer, MambaMixer) and mixer._use_batch_first_ssm(False):
                    raise ValueError("Fused MXFP8 reads do not support batch-first Mamba training")
                self.requires_aligned_rows = True
                self.compact_scales_for_tp |= (
                    linear.parallel_mode == "column" and linear.sequence_parallel
                )
                hook = self._install_replayed_columns_for_wgrad
                if hook in linear._forward_hooks.values():
                    raise RuntimeError("a Linear takes at most one fused read as MXFP8")
                linear.register_forward_hook(hook, with_kwargs=True)
            formats.append(fmt)
        self.return_two_outputs = len(formats) == 2
        self.output_format = formats[0] if formats[0] == formats[-1] else "mxfp8_bf16"

    def link_producers(self, producers, layer, stack_config) -> None:
        """Bind the backward formats for the preceding write's producers."""
        self.update_formats = tuple(
            self._gemm_format(stack_config, p, layer, output_grad=True)[0] for p in producers
        )
        # Shared updates use one gradient. Compact scales also work for a local GEMM.
        self.compact_grad_scales_for_tp = any(
            fmt == "mxfp8" and p.parallel_mode == "row" and p.sequence_parallel
            for p, fmt in zip(producers, self.update_formats)
        )

    @staticmethod
    def _install_replayed_columns_for_wgrad(module, args, kwargs, output):
        if (
            InferenceMode.is_active()
            or not torch.is_grad_enabled()
            or not module.weight.requires_grad
        ):
            return
        operand = args[0] if args else next(iter(kwargs.values()))
        slot = column_slot(operand)
        if slot is None:
            raise RuntimeError("an MXFP8 consumer took a fused read emitted without gradients")
        install_columns(output, operand, slot)

    def apply_write(
        self, pending, shortcut: WriteReadNorm | None = None, *, fp32_residual_connection=None
    ):
        """Apply the write and emit normalized operands for one or two reads."""
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            is_batch_invariant_mode_enabled,
        )

        if fp32_residual_connection is None:
            fp32_residual_connection = self.fp32_residual_connection
        reads = (self,) if shortcut is None else (self, shortcut)
        # Inference builds no autograd graph (and uses the inference MXFP8 eligibility) even with
        # gradients enabled.
        with torch.no_grad() if InferenceMode.is_active() else nullcontext():
            reader_output_formats, reader_compact_scales_for_tp = resolve_handoff_formats(
                pending.routed, reads
            )
            replay_interval, previous_replay_interval = self.replay_intervals
            if not replay_interval.checkpoint_residuals and all(
                fmt == "bf16" for fmt in reader_output_formats
            ):
                replay_interval = None
            rmsnorm_gammas = tuple(
                read.norm.weight if read.norm is not None else read.weight for read in reads
            )
            if shortcut is not None or self.norm is not None:
                # We bypass the norm's forward and may run before the compute read's DDP pre-hook.
                ensure_params_ready(rmsnorm_gammas)
            return fused_seam(
                pending_write=pending,
                wr_read_logits=tuple(read.read_map(return_logits=True) for read in reads),
                rmsnorm_gammas=rmsnorm_gammas,
                wr_num_streams=self.num_streams,
                reader_output_formats=reader_output_formats,
                fp32_residual_connection=fp32_residual_connection,
                return_last_reader_pair=reads[-1].return_two_outputs,
                wr_update_grad_formats=self.update_formats,
                wr_update_grad_compact_scales_for_tp=self.compact_grad_scales_for_tp,
                reader_compact_scales_for_tp=reader_compact_scales_for_tp,
                replay_interval=replay_interval,
                previous_replay_interval=previous_replay_interval,
                rmsnorm_epsilon=self.eps,
                batch_invariant=is_batch_invariant_mode_enabled(),
                fuse_wgrad_accumulation=self.fuse_wgrad_accumulation,
            )

    def forward(
        self,
        hidden_states,
        *,
        fp32_residual_connection=False,
        branch_input_dtype=None,
        execution_context=None,
        recompute_context=None,
    ):
        """Apply the write handed to this read with this read and norm."""
        del hidden_states, branch_input_dtype, execution_context, recompute_context
        item = self.handoff.take()
        if isinstance(item, ResidualBranchInput):
            return item.branch_input, item.state
        residual, branch_input = self.apply_write(
            item, fp32_residual_connection=fp32_residual_connection
        )
        return branch_input, (residual,)


class ShortcutAddWideResidualWriteReadNorm(WriteReadNorm):
    """Apply both shortcut-block reads and hand the compute read its normalized input."""

    def __init__(self, *args, compute_read, **kwargs):
        super().__init__(*args, **kwargs)
        # The compute layer already owns and registers this module.
        object.__setattr__(self, "compute_read", compute_read)

    def forward(self, hidden_states) -> tuple[Tensor, Tensor]:  # pylint: disable=arguments-differ
        compute_read = self.compute_read
        # This seam is the compute read's (its replay interval and epsilon).
        residual, branch_input, shortcut_input = compute_read.apply_write(
            compute_read.handoff.take(), shortcut=self
        )
        compute_read.handoff.put(ResidualBranchInput(branch_input, (residual,)))
        return shortcut_input


def build_shortcut_residual_read(compute_layer, moe_layer, fused, norm_spec):
    """Build the routed read for a shortcut pair, using the incoming seam when present."""
    args = (moe_layer.config, moe_layer.layer_number, "shortcut_routed")
    if fused:
        ((compute_read, _),) = residual_endpoints(compute_layer)
        if isinstance(compute_read, WriteReadNorm):
            if compute_layer.config.sequence_parallel != moe_layer.config.sequence_parallel:
                raise ValueError(
                    "Fusing the shortcut RMSNorm requires matching sequence_parallel settings"
                )
            return ShortcutAddWideResidualWriteReadNorm(
                *args, compute_read=compute_read, norm_spec=norm_spec
            )
    return StreamwiseSigmoidWideResidualRead(*args)


class DeferredWrite(StreamwiseSigmoidWideResidualConnection):
    """Hand branch updates to the next layer's read and return the unwritten residual."""

    def __init__(self, *args, handoff: ResidualStreamHandoff, **kwargs):
        super().__init__(*args, **kwargs)
        self.handoff = handoff

    def forward(  # pylint: disable=arguments-differ
        self,
        branch_output,
        *,
        state,
        dropout_probability,
        training,
        shared=None,
        execution_context=None,
        recompute_context=None,
    ):
        """Defer this write, including the shared expert for a shortcut add."""
        update, bias = branch_output
        if bias is not None:
            raise ValueError("fused residual seams require a bias-free branch projection")
        retain = None if self.retention is None else self.retention(return_logits=True)
        write_logits = self.write_map(return_logits=True)
        pending = PendingWideResidualWrites(state[0], update, shared, write_logits, retain)
        self.handoff.put(pending)
        return state[0]


class FinalWideResidualWrite(StreamwiseSigmoidWideResidualConnection):
    """Apply the ordinary write and trigger the last interval's replay at backward entry."""

    def forward(self, value, *, state, **kwargs):  # pylint: disable=arguments-differ
        output = super().forward(value, state=state, **kwargs)
        _, previous_replay_interval = self.replay_intervals
        previous_replay_interval.close_on(output)
        return output


class WideResidualFusionSubmoduleMixin:
    """Shared spec rewrite for wide-residual transformer and Mamba submodules."""

    def with_residual_fusion(self, layer_number, *, has_incoming, has_outgoing):
        """Select the WR endpoints and move the input RMSNorm into each fused read."""
        from megatron.core.extensions.transformer_engine import (
            TEColumnParallelLinear,
            TELayerNormColumnParallelLinear,
        )
        from megatron.core.tensor_parallel.inference_layers import (
            InferenceColumnParallelLinear,
            InferenceLayerNormColumnParallelLinear,
        )
        from megatron.core.transformer.identity_op import IdentityOp

        if not (has_incoming or has_outgoing):
            raise ValueError("Wide-residual fusion requires at least two layers")

        try:
            ((read, write),) = self.residual_endpoint_fields()
            read_spec = ModuleSpec(WriteReadNorm)
            branches = (((read, read_spec), (write, DeferredWrite)),)
            if not has_incoming:
                return self, branches
            location = self.get_input_layernorm_module()
        except ValueError as exc:
            raise ValueError(
                f"cannot fuse layer {layer_number} ({type(self).__name__}): {exc}"
            ) from exc
        key_map = self.sharded_state_dict_keys_map.copy()
        if len(location) == 1:
            (norm,) = location
            read_spec.params["norm_spec"] = getattr(self, norm)
            overrides = {norm: IdentityOp}
            key_map[f"{read}.norm."] = f"{norm}."
        else:
            branch_name, projection = location
            branch = getattr(self, branch_name)
            # Dense MLP binds submodules by keyword. Attention and mixers use ModuleSpec.
            if isinstance(branch, partial):
                modules, rebuild = branch.keywords["submodules"], partial
            else:
                modules, rebuild = branch.submodules, replace
            linear = {
                TELayerNormColumnParallelLinear: TEColumnParallelLinear,
                InferenceLayerNormColumnParallelLinear: InferenceColumnParallelLinear,
            }.get(getattr(modules, projection, None))
            if linear is None:
                raise ValueError(
                    f"cannot fuse layer {layer_number}: "
                    f"unsupported input RMSNorm at {branch_name}.{projection}"
                )
            modules = replace(modules, **{projection: linear})
            overrides = {branch_name: rebuild(branch, submodules=modules)}
            key_map[f"{read}.weight"] = f"{branch_name}.{projection}.layer_norm_weight"

        if not has_outgoing:
            overrides[write] = FinalWideResidualWrite
        submodules = replace(self, **overrides, sharded_state_dict_keys_map=key_map)
        return submodules, branches


def _wide_residual_endpoints(layer, is_first, is_last):
    """Yield a physical layer's wide-residual read and write pair."""
    try:
        if not layer.config.moe_shortcut_wide_residual_norm_fusion:
            raise ValueError("the layer disables shortcut fusion but its stack enables it")
        if not hasattr(getattr(layer, "submodules_config", None), "residual_endpoint_fields"):
            raise ValueError("missing wide-residual connections")
        ((read, write),) = residual_endpoints(layer)
        if not is_first and not isinstance(read, WriteReadNorm):
            raise ValueError("expected a WriteReadNorm read")
        write_type = FinalWideResidualWrite if is_last else DeferredWrite
        if not isinstance(write, write_type):
            raise ValueError(f"expected {write_type.__name__} for the residual write")
    except ValueError as error:
        raise ValueError(
            f"cannot fuse layer {layer.layer_number} ({type(layer).__name__}): {error}"
        ) from error
    yield read, write


def _make_wide_residual_binder(stack):
    """Link the replay intervals and record producer and consumer modules for precision setup."""
    from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock
    from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

    config = stack.config
    seams = []
    block_ends = None
    if "residual_stream" in config.recompute_modules:
        block_ends = build_recompute_block_end_plan(
            len(stack.layer_config_list),
            config.residual_stream_recompute_num_layers,
            atomic_layer_pairs=stack._residual_stream_atomic_layer_pairs,
        )

    # Shortcut blocks own the routed/shared GEMMs for their MoE layer.
    shortcut_blocks = {
        block.moe_layer: block for block in stack.layers if isinstance(block, ShortcutMoEBlock)
    }

    def bind(source, _write, target, read):
        seams.append(read)
        if len(seams) == len(stack.layer_config_list) - 1:
            ((_, final_write),) = residual_endpoints(target)
            link_replay_intervals(seams, final_write, block_ends)
        if source in shortcut_blocks:
            mlp = source.mlp
            shared = mlp.shared_experts
            shared_fc2 = (
                shared.linear_fc2 if type(shared).forward is SharedExpertMLP.forward else None
            )
            producers = (getattr(mlp, "fc2_latent_proj", None), shared_fc2)
        else:
            producers = source.seam_write_producers()
        read._producer_binding = (producers, source, config)

        if target in shortcut_blocks:
            block = shortcut_blocks[target]
            mlp = target.mlp
            if block.fused_shortcut_read:
                dispatch_input = (
                    mlp.fc1_latent_proj if target.config.moe_latent_size else mlp.token_dispatcher
                )
                block.shortcut_residual_read._consumer_binding = (
                    (mlp.router, dispatch_input),
                    target,
                    config,
                )
            shared = mlp.shared_experts
            consumers = (
                shared.linear_fc1 if type(shared).forward is SharedExpertMLP.forward else shared,
            )
        else:
            consumers = target.seam_read_consumers()
        read._consumer_binding = (consumers, target, config)

    return bind


def wide_residual_fusion_enabled(config, *, is_mtp_layer=False, **kwargs):
    """Enable shortcut fusion only for the wide decoder."""
    return config.moe_shortcut_wide_residual_norm_fusion and not is_mtp_layer


build_wide_residual_stack = partial(
    build_residual_fusion_stack,
    is_enabled=wide_residual_fusion_enabled,
    get_endpoints=_wide_residual_endpoints,
    make_binder=_make_wide_residual_binder,
)


@dataclass
class WideResidualSubmodules:
    """One pair of operations for a physical branch, including fused variants."""

    reader: ModuleSpec | type = StreamwiseSigmoidWideResidualConnection
    writer: ModuleSpec | type = StreamwiseSigmoidWideResidualConnection


def build_wide_residual(spec, core, branch, reader, writer):
    """Build a branch from the stack spec, preserving any fused endpoint overrides."""
    block = build_module(spec, config=core.config)
    # Transitional glue while fusion supplies per-branch endpoints on the layer spec.
    if reader is not None or writer is not None:
        block.submodules = replace(
            block.submodules,
            reader=reader if reader is not None else block.submodules.reader,
            writer=writer if writer is not None else block.submodules.writer,
        )
    block.initialize_layer(core, branch=branch)
    return block


class WideResidual(ResidualBlock):
    """Own one branch's wide read and write, or the stack's stream boundaries."""

    overlap_unsupported_feature = "wide_residual"

    def __init__(self, config, submodules=None):
        super().__init__(config)
        self.submodules = submodules or WideResidualSubmodules()
        self.branch: str | None = None
        self.residual_stream_hidden_size = (
            self.config.wide_residual.num_streams * self.config.hidden_size
        )
        self.branch_input_dtype = config.params_dtype
        self.block_size = self.config.residual_stream_recompute_num_layers
        # Singleton replay must run inside the layer's FSDP backward boundary.
        self.finalize_in_layer = self.block_size == 1

    def initialize_layer(self, core, *, raw_branch=True, branch=None):
        """Build endpoints once after the projections, in checkpoint parameter order."""
        if branch is None:
            raise ValueError("Wide residuals require a wide transformer or Mamba layer spec.")
        if branch == "mamba":
            norm = core.norm
        else:
            if self.config.inference_fuse_tp_communication:
                raise NotImplementedError(
                    "Wide-residual connections do not support fused tensor-parallel inference."
                )
            norm = core.input_layernorm if branch == "self_attention" else core.pre_mlp_layernorm
        if getattr(norm, "returns_residual", False):
            name = {"self_attention": "self-attention", "mlp": "MLP", "mamba": "Mamba"}[branch]
            raise ValueError(
                f"A {name} residual connection cannot be combined with a layer norm "
                "that returns its own residual."
            )
        self.branch = branch
        self.hidden_dropout = core.hidden_dropout
        self.bias_dropout_add_exec_handler = core.bias_dropout_add_exec_handler
        args = (self.config, core.layer_number, branch)
        self.reader = build_module(self.submodules.reader, *args, operation="read")
        self.writer = build_module(self.submodules.writer, *args, operation="write")
        if self.reader.residual_stream_hidden_size != self.residual_stream_hidden_size:
            raise ValueError("Wide residuals must carry num_streams * hidden_size features.")
        if self.reader.branch_hidden_size != self.config.hidden_size:
            raise ValueError("Wide residuals must produce hidden_size features.")
        suffix = {"self_attention": "_self_attn", "mlp": "_mlp", "mamba": ""}[branch]
        self.checkpoint_prefixes = {
            "residual.reader.": f"residual_read{suffix}.",
            "residual.writer.": f"residual_write{suffix}.",
        }

    def write(self, output, state, replay=None):
        result = super().write(output, state, replay)
        if self.branch != "mamba":
            result = make_viewless_tensor(
                inp=result, requires_grad=result.requires_grad, keep_graph=True
            )
        return result

    # Transitional checkpoint formats from before the split into reader and writer.
    load_legacy_state = staticmethod(load_residual_state)
    map_sharded_keys = staticmethod(apply_combined_residual_keys)

    def bind_stack(self, stack):
        super().bind_stack(stack)
        stack.uses_wide_residual_stream = True
        if stack.post_process:
            stack.residual_stream_readout = build_wide_residual_readout(self.config)

    def default_mtp_submodules(self, decoder_submodules):
        """MTP consumes the decoder readout at ordinary hidden width."""
        return replace(decoder_submodules, residual=PlainResidual)

    def initialize_stream(self, hidden_states):
        return expand_wide_residual_stream(hidden_states, self.config.wide_residual.num_streams)

    def finalize_stream(self, stack, hidden_states):
        return apply_module(stack.residual_stream_readout)(hidden_states)

    def recompute_enabled(self):
        return wide_residual_recompute_enabled(self.config, self.training)
