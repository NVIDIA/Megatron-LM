# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Tests for selective wide-residual replay and offload ownership."""

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import megatron.core.full_cuda_graph as full_cuda_graph
from megatron.core.full_cuda_graph import FullCudaGraphWrapper, StaticBufferLoader
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_stack_spec,
    wide_residual_gated_delta_product_inference_stack_spec,
    wide_residual_gated_delta_product_stack_spec,
    wide_residual_hybrid_inference_stack_spec,
    wide_residual_hybrid_stack_spec,
)
from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface,
    PipelineOffloadManager,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import RerunMode, RerunStateMachine
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.ssm.wide_residual_mamba_layer import WideResidualMambaLayer
from megatron.core.tensor_parallel.random import initialize_rng_tracker
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import TwoStageAttentionLayer
from megatron.core.transformer.residual_connection import (
    ResidualBranchOutput,
    ResidualConnection,
    ResidualConnectionState,
)
from megatron.core.transformer.residual_recompute import (
    ResidualStreamRecomputeContext,
    build_residual_stream_recompute_plan,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig, WideResidualConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.wide_residual import (
    StreamwiseSigmoidWideResidualConnection,
    wide_residual_recompute_enabled,
)
from megatron.core.transformer.wide_residual_transformer_layer import WideResidualTransformerLayer
from megatron.core.typed_torch import apply_module
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.single_rank


class _StaticTestConnection(ResidualConnection):
    def __init__(self, stream_width: int, branch_width: int, *, operation):
        super().__init__(stream_width, branch_width, operation=operation)
        if operation == "read":
            self.read_map = nn.Parameter(
                torch.randn(stream_width, branch_width) / stream_width**0.5
            )
        else:
            self.write_map = nn.Parameter(
                torch.randn(branch_width, stream_width) / branch_width**0.5
            )

    def _eager_read(
        self,
        hidden_states: Tensor,
        *,
        fp32_residual_connection: bool,
        branch_input_dtype: torch.dtype | None,
        execution_context: object | None,
    ) -> tuple[Tensor, ResidualConnectionState]:
        del execution_context
        branch_input = hidden_states @ self.read_map
        if branch_input_dtype is not None:
            branch_input = branch_input.to(branch_input_dtype)
        residual = hidden_states.float() if fp32_residual_connection else hidden_states
        return branch_input, (residual,)

    def _checkpoint_read(
        self,
        hidden_states,
        context,
        *,
        fp32_residual_connection,
        branch_input_dtype,
        execution_context,
    ):
        def read_branch(stream):
            branch_input, _ = self._eager_read(
                stream,
                fp32_residual_connection=False,
                branch_input_dtype=branch_input_dtype,
                execution_context=execution_context,
            )
            return branch_input

        branch_input = context.checkpoint(read_branch, hidden_states)
        residual = hidden_states.float() if fp32_residual_connection else hidden_states
        return branch_input, (residual,)

    def _checkpoint_write(
        self, branch_output, state, context, *, dropout_probability, training, execution_context
    ):
        is_tuple = isinstance(branch_output, tuple)
        output, bias = branch_output if is_tuple else (branch_output, None)

        def write_update(update, bias, *connection_state):
            return self._eager_write(
                (update, bias) if is_tuple else update,
                state=connection_state,
                dropout_probability=dropout_probability,
                training=training,
                execution_context=execution_context,
            )

        return context.checkpoint(write_update, output, bias, *state)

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
        update, bias = branch_output if isinstance(branch_output, tuple) else (branch_output, None)
        if bias is not None:
            update = update + bias
        update = F.dropout(update, p=dropout_probability, training=training)
        return state[0] + update @ self.write_map


class _HeavyTestBranch(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.projection = nn.Linear(width, width)
        self.output_bias = nn.Parameter(torch.randn(width))

    def forward(self, hidden_states: Tensor) -> tuple[Tensor, Tensor]:
        return F.gelu(self.projection(hidden_states)), self.output_bias


class _ForwardScaledWideConnection(StreamwiseSigmoidWideResidualConnection):
    """A compatible forward override around the real WR implementation."""

    def forward(self, value, **kwargs):
        self.forward_calls = getattr(self, "forward_calls", 0) + 1
        self.forward_input = value
        result = super().forward(value, **kwargs)
        if self.operation == "read":
            branch, state = result
            self.forward_state = state
            return branch * 1.125, state
        return result * 0.875


class _StaticResidualChain(nn.Module):
    def __init__(self, stream_width: int = 12, branch_width: int = 6):
        super().__init__()
        self.connections = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _StaticTestConnection(stream_width, branch_width, operation=operation)
                        for operation in ("read", "write")
                    ]
                )
                for _ in range(2)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(branch_width) for _ in range(2)])
        self.branches = nn.ModuleList([_HeavyTestBranch(branch_width) for _ in range(2)])

    def forward(
        self, hidden_states: Tensor, contexts: list[ResidualStreamRecomputeContext] | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        managed_outputs = []
        for index, ((reader, writer), norm, branch) in enumerate(
            zip(self.connections, self.norms, self.branches)
        ):
            context = contexts[index] if contexts is not None else None
            if context is None:
                branch_input, state = apply_module(reader)(
                    hidden_states, fp32_residual_connection=False
                )
                branch_input = apply_module(norm)(branch_input)
            else:
                branch_input, state = apply_module(reader)(
                    hidden_states, recompute_context=context, fp32_residual_connection=False
                )
                branch_input = context.checkpoint(apply_module(norm), branch_input)

            branch_output = apply_module(branch)(branch_input)
            if context is not None and not context.is_block_end:
                hidden_states = apply_module(writer)(
                    branch_output,
                    state=state,
                    recompute_context=context,
                    dropout_probability=0.2,
                    training=True,
                )
            else:
                hidden_states = apply_module(writer)(
                    branch_output, state=state, dropout_probability=0.2, training=True
                )

            if context is not None and context.is_block_end:
                managed_outputs = [
                    output
                    for checkpoint in context.manager.checkpoints
                    for output in checkpoint.outputs
                ]
                context.finalize(hidden_states)

        return hidden_states, managed_outputs


class _ConfigNorm(nn.LayerNorm):
    def __init__(self, config, hidden_size, eps=None):
        super().__init__(hidden_size, eps=eps or 1.0e-5)
        self.output_dtype = config.params_dtype

    def forward(self, hidden_states):
        assert hidden_states.dtype == self.output_dtype
        return super().forward(hidden_states)


class _TransformerBranch(nn.Module):
    def __init__(self, config, *args, **kwargs):
        super().__init__()
        del args, kwargs
        self.projection = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states, *args, **kwargs):
        del args, kwargs
        return F.gelu(self.projection(hidden_states)), None


class _MambaMixer(_TransformerBranch):
    pass


class _TwoStageMambaMixer(_MambaMixer, TwoStageAttentionLayer):
    def supports_two_stage_attention(self) -> bool:
        return True

    def forward_pre_attn_and_core_attn(self, hidden_states, **_kwargs):
        return F.gelu(self.projection(hidden_states))

    def forward_post_core_attn(self, ssm_output):
        return ssm_output, None


class _ShortcutMoEMLP(nn.Module):
    """Minimal MoE MLP implementing the ShortcutMoEBlock protocol."""

    def __init__(self, config, *args, pg_collection=None, **kwargs):
        super().__init__()
        del args, kwargs
        self.tp_group = pg_collection.tp if pg_collection is not None else None
        self.router_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.expert_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.shared_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def route(self, hidden_states, padding_mask=None, packed_seq_params=None):
        del padding_mask, packed_seq_params
        return torch.sigmoid(self.router_proj(hidden_states)), None

    def preprocess(
        self, hidden_states, probs, routing_map, padding_mask=None, packed_seq_params=None
    ):
        del routing_map, padding_mask, packed_seq_params
        return hidden_states, probs

    def dispatch(self, hidden_states, probs):
        return hidden_states, probs

    def routed_experts_compute(self, hidden_states, probs):
        return F.gelu(self.expert_proj(hidden_states)) * probs, None

    def combine(self, output):
        return output

    def shared_experts_compute(self, hidden_states):
        return F.gelu(self.shared_proj(hidden_states))

    def postprocess(self, combined_output, shared_expert_output):
        return combined_output + shared_expert_output


class _RecordingTransformerLayer(WideResidualTransformerLayer):
    def forward(self, *args, **kwargs):
        self.received_residual_recompute_kwarg = "residual_stream_recompute_context" in kwargs
        return super().forward(*args, **kwargs)


class _RecordingOrdinaryTransformerLayer(TransformerLayer):
    def forward(self, *args, **kwargs):
        self.received_residual_recompute_kwarg = "residual_stream_recompute_context" in kwargs
        return super().forward(*args, **kwargs)


class _RecordingMambaLayer(WideResidualMambaLayer):
    def forward(self, *args, **kwargs):
        self.event_log.append("mamba_forward")
        self.received_packed_seq_params = kwargs.get("packed_seq_params")
        self.received_residual_recompute_context = kwargs.get("residual_stream_recompute_context")
        return super().forward(*args, **kwargs)


class _OffloadedQKVBranch(_TransformerBranch):
    """Small branch that exercises a nested fine-grained offload group."""

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.offload_qkv_linear = config.fine_grained_activation_offloading and "qkv_linear" in (
            config.offload_modules or []
        )
        self.input_offload_exclusions: list[bool] = []

    def forward(self, hidden_states, *args, **kwargs):
        del args, kwargs
        self.input_offload_exclusions.append(bool(getattr(hidden_states, "_do_not_offload", False)))
        prepared = self.projection(hidden_states)
        offload_manager = FineGrainedActivationOffloadingInterface(
            self.offload_qkv_linear, prepared, "qkv_linear"
        )
        with offload_manager as prepared:
            output = F.gelu(prepared)
        output = offload_manager.group_offload(output)
        return output, None


class _RecordingOffloadInterface:
    created: list[tuple[str, bool]] = []
    excluded: list[Tensor] = []

    def __init__(self, offload: bool, tensor: Tensor, name: str):
        self.offload = offload
        self.tensor = tensor
        self.name = name
        self.created.append((name, offload))

    def __enter__(self) -> Tensor:
        return self.tensor

    def __exit__(self, *_args) -> None:
        return None

    def group_offload(self, tensor: Tensor, **_kwargs) -> Tensor:
        return tensor

    @classmethod
    def mark_not_offload(cls, tensor: Tensor) -> None:
        tensor._do_not_offload = True
        cls.excluded.append(tensor)

    @classmethod
    def reset(cls) -> None:
        cls.created.clear()
        cls.excluded.clear()


def _process_groups() -> ProcessGroupCollection:
    return ProcessGroupCollection.use_mpu_process_groups()


def _wide_recompute_config(
    *,
    num_layers: int = 2,
    hidden_size: int = 8,
    activation_offloading: bool = False,
    fp32_residual_connection: bool = False,
) -> TransformerConfig:
    return TransformerConfig(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=2,
        hidden_dropout=0.0,
        bias_dropout_fusion=False,
        use_cpu_initialization=True,
        bf16=fp32_residual_connection,
        params_dtype=torch.bfloat16 if fp32_residual_connection else torch.float32,
        fp32_residual_connection=fp32_residual_connection,
        recompute_granularity="selective",
        recompute_modules=["residual_stream"],
        residual_stream_recompute_num_layers=2,
        fine_grained_activation_offloading=activation_offloading,
        offload_modules=(["attn_norm", "mlp_norm", "qkv_linear"] if activation_offloading else []),
        min_offloaded_tensor_size=1,
        wide_residual=WideResidualConfig(
            num_streams=3,
            streamwise_sigmoid_init_scale=0.01,
            learned_retention=True,
            retention_init=0.999,
            retention_max_forget=0.10,
        ),
    )


def _layer_spec() -> ModuleSpec:
    return ModuleSpec(
        module=WideResidualTransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=_ConfigNorm,
            self_attention=_TransformerBranch,
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=_ConfigNorm,
            mlp=_TransformerBranch,
            mlp_bda=get_bias_dropout_add,
        ),
    )


def _offloaded_qkv_layer_spec() -> ModuleSpec:
    spec = _layer_spec()
    spec.submodules.self_attention = _OffloadedQKVBranch
    return spec


def _recording_layer_spec() -> ModuleSpec:
    spec = _layer_spec()
    spec.module = _RecordingTransformerLayer
    return spec


def _ordinary_recording_layer_spec() -> ModuleSpec:
    spec = _layer_spec()
    spec.module = _RecordingOrdinaryTransformerLayer
    return spec


def _mamba_spec() -> ModuleSpec:
    return ModuleSpec(
        module=WideResidualMambaLayer,
        submodules=MambaLayerSubmodules(
            norm=_ConfigNorm, mixer=_MambaMixer, mamba_bda=get_bias_dropout_add
        ),
    )


def _ordinary_mamba_spec() -> ModuleSpec:
    spec = _mamba_spec()
    spec.module = MambaLayer
    return spec


def _recording_mamba_spec() -> ModuleSpec:
    spec = _mamba_spec()
    spec.module = _RecordingMambaLayer
    return spec


def _two_stage_mamba_spec() -> ModuleSpec:
    return ModuleSpec(
        module=WideResidualMambaLayer,
        submodules=MambaLayerSubmodules(
            norm=_ConfigNorm, mixer=_TwoStageMambaMixer, mamba_bda=get_bias_dropout_add
        ),
    )


def _shortcut_moe_spec() -> ModuleSpec:
    return ModuleSpec(
        module=WideResidualTransformerLayer,
        submodules=TransformerLayerSubmodules(
            pre_mlp_layernorm=_ConfigNorm, mlp=_ShortcutMoEMLP, mlp_bda=get_bias_dropout_add
        ),
    )


def _assert_matching_gradients(reference: nn.Module, recomputed: nn.Module) -> None:
    for (reference_name, reference_parameter), (recomputed_name, recomputed_parameter) in zip(
        reference.named_parameters(), recomputed.named_parameters()
    ):
        assert reference_name == recomputed_name
        torch.testing.assert_close(recomputed_parameter.grad, reference_parameter.grad)


def test_residual_connection_subclass_honors_requested_branch_dtype():
    """Each concrete reader owns its requested branch dtype conversion."""

    connection = _StaticTestConnection(stream_width=12, branch_width=6, operation="read")
    hidden_states = torch.randn(4, 12, dtype=torch.float32)

    branch_input, state = connection(
        hidden_states, fp32_residual_connection=True, branch_input_dtype=torch.bfloat16
    )

    expected = (hidden_states @ connection.read_map).to(torch.bfloat16)
    assert branch_input.dtype == torch.bfloat16
    assert torch.equal(branch_input, expected)
    assert connection.residual_stream(state) is hidden_states


def test_checkpoint_fp32_state_promotion_aliases_an_already_fp32_stream():
    """Replay's defensive FP32 promotion must not allocate for normal FP32 ingress."""

    connection = _StaticTestConnection(stream_width=12, branch_width=6, operation="read")
    hidden_states = torch.randn(4, 12, dtype=torch.float32, requires_grad=True)
    context = build_residual_stream_recompute_plan(num_layers=1, block_size=1)[0]

    _, state = connection(
        hidden_states,
        recompute_context=context,
        fp32_residual_connection=True,
        branch_input_dtype=torch.bfloat16,
    )

    residual_stream = connection.residual_stream(state)
    assert residual_stream is hidden_states
    assert residual_stream.data_ptr() == hidden_states.data_ptr()


@pytest.mark.parametrize("invalid_dtype", ["bfloat16", torch.int32])
def test_residual_connection_rejects_invalid_branch_dtype(invalid_dtype):
    connection = _StaticTestConnection(stream_width=12, branch_width=6, operation="read")
    hidden_states = torch.randn(4, 12)

    with pytest.raises(TypeError, match="branch_input_dtype"):
        connection(hidden_states, fp32_residual_connection=False, branch_input_dtype=invalid_dtype)


def test_residual_connection_rejects_branch_dtype_on_write():
    connection = _StaticTestConnection(stream_width=12, branch_width=6, operation="write")
    hidden_states = torch.randn(4, 12)

    with pytest.raises(TypeError, match="read-only"):
        connection(
            torch.randn(4, 6),
            state=(hidden_states,),
            branch_input_dtype=torch.bfloat16,
            dropout_probability=0.0,
            training=False,
        )


class TestResidualStreamRecomputePlan:
    def test_partitions_local_layers_into_ordered_blocks(self):
        contexts = build_residual_stream_recompute_plan(num_layers=5, block_size=2)

        assert [context.is_block_end for context in contexts] == [False, True, False, True, True]
        assert contexts[0].manager is contexts[1].manager
        assert contexts[2].manager is contexts[3].manager
        assert contexts[1].manager is not contexts[2].manager

    def test_keeps_atomic_layer_pairs_in_one_replay_block(self):
        contexts = build_residual_stream_recompute_plan(
            num_layers=8, block_size=4, atomic_layer_pairs=[(3, 4), (5, 6)]
        )

        assert [context.is_block_end for context in contexts] == [
            False,
            False,
            True,
            False,
            False,
            False,
            True,
            True,
        ]
        assert contexts[3].manager is contexts[4].manager
        assert contexts[5].manager is contexts[6].manager
        assert contexts[2].manager is not contexts[3].manager
        assert contexts[6].manager is not contexts[7].manager

    @pytest.mark.parametrize(
        "atomic_layer_pairs", [[(1, 1)], [(1, 3)], [(-1, 0)], [(2, 3)], [(0, 1), (1, 2)]]
    )
    def test_rejects_invalid_atomic_layer_pairs(self, atomic_layer_pairs):
        with pytest.raises(ValueError, match="adjacent in-range|must not overlap"):
            build_residual_stream_recompute_plan(
                num_layers=3, block_size=2, atomic_layer_pairs=atomic_layer_pairs
            )

    @pytest.mark.parametrize("invalid_block_size", [False, 0, -1, 1.5])
    def test_rejects_invalid_block_size(self, invalid_block_size):
        with pytest.raises(ValueError, match="positive integer"):
            build_residual_stream_recompute_plan(2, invalid_block_size)

    def test_training_gate(self):
        config = _wide_recompute_config()
        assert wide_residual_recompute_enabled(config, training=True)
        assert not wide_residual_recompute_enabled(config, training=False)
        with torch.no_grad():
            assert not wide_residual_recompute_enabled(config, training=True)


class TestResidualStreamRecomputeConfig:
    def test_requires_wide_residual(self):
        with pytest.raises(ValueError, match="requires a configured wide residual"):
            TransformerConfig(
                num_layers=2,
                hidden_size=8,
                num_attention_heads=2,
                recompute_granularity="selective",
                recompute_modules=["residual_stream"],
            )

    @staticmethod
    def _config_with_cuda_graphs(**cuda_graph_overrides) -> TransformerConfig:
        return TransformerConfig(
            num_layers=2,
            hidden_size=8,
            num_attention_heads=2,
            recompute_granularity="selective",
            recompute_modules=["residual_stream"],
            wide_residual=WideResidualConfig(num_streams=3),
            **cuda_graph_overrides,
        )

    @pytest.mark.parametrize("cuda_graph_impl", ["none", "full_iteration"])
    def test_accepts_eager_and_full_iteration_cuda_graphs(self, cuda_graph_impl):
        """The checkpoint manager spans layers, which only a whole-step graph can capture."""
        config = self._config_with_cuda_graphs(cuda_graph_impl=cuda_graph_impl, hidden_dropout=0.0)
        assert config.cuda_graph_impl == cuda_graph_impl
        assert "residual_stream" in config.recompute_modules

    def test_rejects_hidden_dropout_under_full_iteration_cuda_graphs(self):
        """Capture skips the RNG snapshot, so the recomputed dropout mask would differ."""
        self._config_with_cuda_graphs(cuda_graph_impl="none", hidden_dropout=0.1)
        with pytest.raises(ValueError, match="requires hidden_dropout=0"):
            self._config_with_cuda_graphs(cuda_graph_impl="full_iteration", hidden_dropout=0.1)

    @pytest.mark.parametrize(
        "deprecated_cuda_graph",
        [{"cuda_graph_modules": "full_iteration"}, {"cuda_graph_scope": "full_iteration"}],
        ids=("cuda_graph_modules", "cuda_graph_scope"),
    )
    def test_rejects_hidden_dropout_under_migrated_full_iteration_cuda_graphs(
        self, deprecated_cuda_graph
    ):
        """Deprecated options that enable full-iteration graphs are checked after migration."""
        with pytest.raises(ValueError, match="requires hidden_dropout=0"):
            self._config_with_cuda_graphs(hidden_dropout=0.1, **deprecated_cuda_graph)

    def test_rejects_per_layer_cuda_graphs(self):
        """wide_residual allows local block-scope graphs, but the recompute cannot sit in one."""
        with pytest.raises(ValueError, match="requires cuda_graph_impl='none' or 'full_iteration'"):
            self._config_with_cuda_graphs(
                cuda_graph_impl="local", inference_cuda_graph_scope="block"
            )

    def test_block_size_requires_residual_stream_recompute(self):
        with pytest.raises(ValueError, match="residual_stream_recompute_num_layers requires"):
            TransformerConfig(
                num_layers=2,
                hidden_size=8,
                num_attention_heads=2,
                residual_stream_recompute_num_layers=2,
                wide_residual=WideResidualConfig(num_streams=3),
            )

    @pytest.mark.parametrize("block_size", [False, 0, -1, 1.5])
    def test_rejects_invalid_block_size(self, block_size):
        with pytest.raises(ValueError, match="positive integer"):
            TransformerConfig(
                num_layers=2,
                hidden_size=8,
                num_attention_heads=2,
                recompute_granularity="selective",
                recompute_modules=["residual_stream"],
                residual_stream_recompute_num_layers=block_size,
                wide_residual=WideResidualConfig(num_streams=3),
            )

    def test_inherits_wide_residual_cuda_graph_guard(self):
        with pytest.raises(NotImplementedError, match="wide_residual supports CUDA graphs only"):
            TransformerConfig(
                num_layers=2,
                hidden_size=8,
                num_attention_heads=2,
                recompute_granularity="selective",
                recompute_modules=["residual_stream"],
                cuda_graph_impl="local",
                wide_residual=WideResidualConfig(num_streams=3),
            )

    def test_reports_connected_norm_offload_ownership(self):
        with pytest.warns(UserWarning, match="Residual-stream recomputation owns"):
            config = _wide_recompute_config(activation_offloading=True)

        assert config.offload_modules == ["attn_norm", "mlp_norm", "qkv_linear"]


class TestWideResidualHybridConstruction:
    @pytest.mark.parametrize(
        "wide_stack_spec",
        [
            wide_residual_hybrid_stack_spec,
            wide_residual_gated_delta_product_stack_spec,
            wide_residual_hybrid_inference_stack_spec,
            wide_residual_gated_delta_product_inference_stack_spec,
        ],
    )
    def test_static_specs_name_explicit_wide_layer_classes(self, wide_stack_spec):
        ordinary = hybrid_stack_spec.submodules
        wide = wide_stack_spec.submodules

        assert ordinary.mamba_layer.module is MambaLayer
        assert wide.mamba_layer.module is WideResidualMambaLayer
        for name in (
            "gdn_layer",
            "attention_layer",
            "dsa_layer",
            "mla_layer",
            "mlp_layer",
            "moe_layer",
        ):
            layer_spec = getattr(wide, name)
            if layer_spec is not None:
                assert layer_spec.module is WideResidualTransformerLayer

    def test_ordinary_mamba_layer_rejects_wide_config(self):
        config = _wide_recompute_config(num_layers=1)
        with pytest.raises(ValueError, match="WideResidualMambaLayer"):
            build_module(_ordinary_mamba_spec(), config=config, layer_number=1)


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestResidualStreamRecomputeIntegration:
    def setup_method(self):
        Utils.initialize_model_parallel()
        initialize_rng_tracker(force_reset=True)

    def teardown_method(self):
        FineGrainedActivationOffloadingInterface.reset_instance()
        Utils.destroy_model_parallel()

    def test_ordered_replay_matches_reference_and_keeps_boundary_live(self):
        torch.manual_seed(1234)
        reference = _StaticResidualChain().cuda()
        recomputed = copy.deepcopy(reference).cuda()
        reference_input = torch.randn(4, 3, 12, device="cuda", requires_grad=True)
        recomputed_input = reference_input.detach().clone().requires_grad_(True)

        torch.manual_seed(5678)
        torch.cuda.manual_seed_all(5678)
        reference_output, _ = reference(reference_input)
        reference_output.square().mean().backward()

        operation_counts = {"connections": 0, "norms": 0, "branches": 0}
        for pair in recomputed.connections:
            for connection in pair:
                connection.register_forward_pre_hook(
                    lambda *_: operation_counts.__setitem__(
                        "connections", operation_counts["connections"] + 1
                    )
                )
        for norm in recomputed.norms:
            norm.register_forward_pre_hook(
                lambda *_: operation_counts.__setitem__("norms", operation_counts["norms"] + 1)
            )
        for branch in recomputed.branches:
            branch.register_forward_pre_hook(
                lambda *_: operation_counts.__setitem__(
                    "branches", operation_counts["branches"] + 1
                )
            )

        torch.manual_seed(5678)
        torch.cuda.manual_seed_all(5678)
        recomputed_output, managed_outputs = recomputed(
            recomputed_input, build_residual_stream_recompute_plan(2, 2)
        )
        torch.testing.assert_close(recomputed_output, reference_output)
        assert recomputed_input.untyped_storage().size() > 0
        assert recomputed_output.untyped_storage().size() > 0
        assert managed_outputs
        assert all(output.untyped_storage().size() == 0 for output in managed_outputs)

        recomputed_output.square().mean().backward()

        assert all(output.untyped_storage().size() > 0 for output in managed_outputs)
        torch.testing.assert_close(recomputed_input.grad, reference_input.grad)
        _assert_matching_gradients(reference, recomputed)
        assert operation_counts == {"connections": 4, "norms": 4, "branches": 2}

    @pytest.mark.parametrize("checkpointed", [False, True])
    @pytest.mark.parametrize("dropout_probability", [0.0, 0.25])
    def test_wide_connection_hooks_and_forward_override_preserve_values_and_aliases(
        self, checkpointed, dropout_probability
    ):
        """Hooks surround the logical call; replay only rebuilds WR's numerical operations."""
        config = _wide_recompute_config()
        actual, reference = (
            nn.ModuleList(
                connection_type(config, 1, "test", operation=operation)
                for operation in ("read", "write")
            ).cuda()
            for connection_type in (
                _ForwardScaledWideConnection,
                StreamwiseSigmoidWideResidualConnection,
            )
        )
        reference.load_state_dict(actual.state_dict())
        counts = {operation: dict(pre=0, post=0, backward=0) for operation in ("read", "write")}
        prepared = {}

        def pre_hook(module, args):
            counts[module.operation]["pre"] += 1
            value = args[0] * 1.25 + 0.1
            prepared[module.operation] = value
            return (value,)

        def post_hook(module, args, output):
            counts[module.operation]["post"] += 1
            if module.operation == "read":
                branch, state = output
                return branch + 0.05, state
            return output + 0.07

        def backward_hook(module, grad_input, grad_output):
            counts[module.operation]["backward"] += 1
            assert len(grad_input) == 1 and grad_input[0] is not None

        for connection in actual:
            connection.register_forward_pre_hook(pre_hook)
            connection.register_forward_hook(post_hook)
            connection.register_full_backward_hook(backward_hook)

        value = torch.randn(4, 2, 24, device="cuda", requires_grad=True)
        expected_value = value.detach().clone().requires_grad_(True)
        # Use the same dropout mask without consuming RNG ahead of the actual forward.
        with torch.random.fork_rng(devices=[value.device.index] if value.is_cuda else []):
            expected_branch, expected_state = reference[0](expected_value * 1.25 + 0.1)
            expected_branch = expected_branch * 1.125 + 0.05
            expected = reference[1](
                expected_branch.sin() * 1.25 + 0.1,
                state=expected_state,
                dropout_probability=dropout_probability,
                training=True,
            )
            expected = (expected * 0.875 + 0.07).tanh()

        context = build_residual_stream_recompute_plan(1, 1)[0]
        recompute_context = context if checkpointed else None
        branch, state = actual[0](value, recompute_context=recompute_context)
        output = actual[1](
            branch.sin(),
            state=state,
            recompute_context=recompute_context,
            dropout_probability=dropout_probability,
            training=True,
        )
        output = output.tanh()  # A live terminal boundary outside the two replayed operations.
        rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state(value.device) if value.is_cuda else None
        assert state[0] is actual[0].forward_input
        assert actual[0].forward_state is state
        for connection in actual:
            module_input = connection.forward_input
            assert module_input is not prepared[connection.operation]
            assert module_input.data_ptr() == prepared[connection.operation].data_ptr()
        torch.testing.assert_close(state[0], expected_state[0], rtol=0, atol=0)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        managed = [tensor for item in context.manager.checkpoints for tensor in item.outputs]
        assert len(managed) == (2 if checkpointed else 0)
        if checkpointed:
            context.finalize(output)
            assert all(tensor.untyped_storage().size() == 0 for tensor in managed)
        assert state[0].untyped_storage().size() > 0
        output.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(torch.get_rng_state(), rng_state, rtol=0, atol=0)
        if cuda_rng_state is not None:
            torch.testing.assert_close(
                torch.cuda.get_rng_state(value.device), cuda_rng_state, rtol=0, atol=0
            )
        assert all(tensor.untyped_storage().size() > 0 for tensor in managed)
        torch.testing.assert_close(value.grad, expected_value.grad)
        _assert_matching_gradients(reference, actual)
        for connection in actual:
            assert connection.forward_calls == 1
            assert counts[connection.operation] == dict(pre=1, post=1, backward=1)

    def test_replay_owns_connected_norms_under_fine_grained_offload(self):
        with pytest.warns(UserWarning, match="Residual-stream recomputation owns"):
            config = _wide_recompute_config(num_layers=1, activation_offloading=True)
        layer = build_module(
            _layer_spec(),
            config=config,
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        ).cuda()
        layer.off_interface = _RecordingOffloadInterface
        _RecordingOffloadInterface.reset()

        hidden_states = torch.randn(4, 3, 24, device="cuda", requires_grad=True)
        context = build_residual_stream_recompute_plan(1, 1)[0]
        output, _ = layer(
            hidden_states, attention_mask=None, residual_stream_recompute_context=context
        )
        context.finalize(output)
        output.square().mean().backward()

        assert dict(_RecordingOffloadInterface.created) == {"attn_norm": False, "mlp_norm": False}
        assert len(_RecordingOffloadInterface.excluded) == 2
        assert all(
            getattr(output, "_do_not_offload", False)
            for output in _RecordingOffloadInterface.excluded
        )

    def test_replay_composes_with_nested_qkv_offload(self):
        with pytest.warns(UserWarning, match="Residual-stream recomputation owns"):
            offloaded_config = _wide_recompute_config(activation_offloading=True)
        reference_config = copy.deepcopy(offloaded_config)
        reference_config.fine_grained_activation_offloading = False
        reference_config.offload_modules = []

        torch.manual_seed(1234)
        submodules = HybridStackSubmodules(attention_layer=_offloaded_qkv_layer_spec())
        layer_types = [Symbols.ATTENTION, Symbols.ATTENTION]
        reference = HybridStack(
            reference_config,
            submodules,
            layer_type_list=layer_types,
            post_layer_norm=False,
            pg_collection=_process_groups(),
        ).cuda()
        offloaded = HybridStack(
            offloaded_config,
            submodules,
            layer_type_list=layer_types,
            post_layer_norm=False,
            pg_collection=_process_groups(),
        ).cuda()
        offloaded.load_state_dict(reference.state_dict())

        reference_input = torch.randn(
            32, 3, reference_config.hidden_size, device="cuda", requires_grad=True
        )
        offloaded_input = reference_input.detach().clone().requires_grad_(True)
        reference_output = reference(hidden_states=reference_input, attention_mask=None)
        reference_output.float().square().mean().backward()

        FineGrainedActivationOffloadingInterface.reset_instance()
        FineGrainedActivationOffloadingInterface.init_chunk_handler(
            pp_rank=0,
            vp_size=None,
            vp_stage=None,
            min_offloaded_tensor_size=1,
            delta_offload_bytes_across_pp_ranks=0,
            activation_offload_fraction=1.0,
        )
        offloaded_output = offloaded(hidden_states=offloaded_input, attention_mask=None)
        offloaded_output.float().square().mean().backward()
        FineGrainedActivationOffloadingInterface.reset()

        offload_summary = PipelineOffloadManager.get_instance().offload_summary_bytes
        assert offload_summary.get("qkv_linear", 0) > 0
        assert "attn_norm" not in offload_summary
        assert "mlp_norm" not in offload_summary
        assert all(
            layer.self_attention.input_offload_exclusions == [True] for layer in offloaded.layers
        )
        torch.testing.assert_close(offloaded_output, reference_output)
        torch.testing.assert_close(offloaded_input.grad, reference_input.grad)
        _assert_matching_gradients(reference, offloaded)

    @pytest.mark.parametrize(
        "fp32_residual_connection", [False, True], ids=["native-residual", "fp32-residual"]
    )
    def test_mamba_layer_matches_eager_forward_and_backward(self, fp32_residual_connection):
        config = _wide_recompute_config(
            num_layers=1, hidden_size=64, fp32_residual_connection=fp32_residual_connection
        )
        layer_spec = _mamba_spec()
        torch.manual_seed(1234)
        reference = (
            build_module(layer_spec, config=config, layer_number=1, pg_collection=_process_groups())
            .cuda()
            .to(dtype=config.params_dtype)
        )
        recomputed = (
            build_module(layer_spec, config=config, layer_number=1, pg_collection=_process_groups())
            .cuda()
            .to(dtype=config.params_dtype)
        )
        recomputed.load_state_dict(reference.state_dict())

        input_dtype = torch.float32 if fp32_residual_connection else config.params_dtype
        reference_input = torch.randn(
            128,
            2,
            config.wide_residual.num_streams * config.hidden_size,
            device="cuda",
            dtype=input_dtype,
            requires_grad=True,
        )
        recomputed_input = reference_input.detach().clone().requires_grad_(True)
        read_dtypes = {"eager": [], "replay": []}
        state_dtypes = {"eager": [], "replay": []}
        read_grad_fns = {"eager": [], "replay": []}

        def record_read(mode):
            def hook(_module, _args, kwargs, output):
                branch_input, state = output
                read_dtypes[mode].append(branch_input.dtype)
                state_dtypes[mode].append(state[0].dtype)
                read_grad_fns[mode].append(type(branch_input.grad_fn).__name__)

            return hook

        reference.residual_read.register_forward_hook(record_read("eager"), with_kwargs=True)
        recomputed.residual_read.register_forward_hook(record_read("replay"), with_kwargs=True)
        reference_output = reference(reference_input)
        reference_output.square().mean().backward()

        context = build_residual_stream_recompute_plan(1, 1)[0]
        recomputed_output = recomputed(recomputed_input, residual_stream_recompute_context=context)
        assert len(context.manager.checkpoints) == 2
        context.finalize(recomputed_output)
        recomputed_output.square().mean().backward()

        torch.testing.assert_close(recomputed_output, reference_output)
        torch.testing.assert_close(recomputed_input.grad, reference_input.grad)
        _assert_matching_gradients(reference, recomputed)
        assert read_dtypes["eager"]
        assert read_dtypes["replay"]
        assert all(dtype == config.params_dtype for dtype in read_dtypes["eager"])
        assert all(dtype == config.params_dtype for dtype in read_dtypes["replay"])
        expected_state_dtype = torch.float32 if fp32_residual_connection else input_dtype
        assert all(dtype == expected_state_dtype for dtype in state_dtypes["eager"])
        assert all(dtype == expected_state_dtype for dtype in state_dtypes["replay"])
        assert all(name == "_StreamwiseSigmoidReadBackward" for name in read_grad_fns["eager"])
        assert all(name == "_RegionFunctionBackward" for name in read_grad_fns["replay"])
        assert len(read_grad_fns["replay"]) == len(read_grad_fns["eager"]) == 1

    @pytest.mark.parametrize(
        "fp32_residual_connection", [False, True], ids=["native-residual", "fp32-residual"]
    )
    @pytest.mark.parametrize("block_size", [1, 2], ids=["layer-replay", "stack-replay"])
    def test_hybrid_stack_matches_eager_forward_and_backward(
        self, fp32_residual_connection, block_size
    ):
        recomputed_config = _wide_recompute_config(
            fp32_residual_connection=fp32_residual_connection
        )
        recomputed_config.residual_stream_recompute_num_layers = block_size
        reference_config = copy.deepcopy(recomputed_config)
        reference_config.recompute_granularity = None
        reference_config.recompute_modules = ["core_attn"]
        reference_config.residual_stream_recompute_num_layers = None
        submodules = HybridStackSubmodules(
            mamba_layer=_mamba_spec(), attention_layer=_recording_layer_spec()
        )
        layer_types = [Symbols.MAMBA, Symbols.ATTENTION]

        torch.manual_seed(1234)
        reference = (
            HybridStack(
                reference_config,
                submodules,
                layer_type_list=layer_types,
                post_layer_norm=False,
                pg_collection=_process_groups(),
            )
            .cuda()
            .to(dtype=reference_config.params_dtype)
        )
        recomputed = (
            HybridStack(
                recomputed_config,
                submodules,
                layer_type_list=layer_types,
                post_layer_norm=False,
                pg_collection=_process_groups(),
            )
            .cuda()
            .to(dtype=recomputed_config.params_dtype)
        )
        recomputed.load_state_dict(reference.state_dict())

        input_dtype = torch.float32 if fp32_residual_connection else reference_config.params_dtype
        reference_input = torch.randn(4, 3, 8, device="cuda", dtype=input_dtype, requires_grad=True)
        recomputed_input = reference_input.detach().clone().requires_grad_(True)
        reference_output = reference(hidden_states=reference_input, attention_mask=None)
        reference_output.square().mean().backward()
        recomputed_output = recomputed(hidden_states=recomputed_input, attention_mask=None)
        recomputed_output.square().mean().backward()

        assert reference_output.shape == reference_input.shape
        assert not reference.layers[1].received_residual_recompute_kwarg
        assert recomputed.layers[1].received_residual_recompute_kwarg
        torch.testing.assert_close(recomputed_output, reference_output)
        torch.testing.assert_close(recomputed_input.grad, reference_input.grad)
        _assert_matching_gradients(reference, recomputed)
        expected_dtype = torch.float32 if fp32_residual_connection else input_dtype
        assert reference_output.dtype == expected_dtype
        assert recomputed_output.dtype == expected_dtype

    @pytest.mark.parametrize("block_size", [1, 2])
    def test_hybrid_mamba_cp_layout_replay_finalization(self, monkeypatch, block_size):
        config = _wide_recompute_config(num_layers=1)
        config.residual_stream_recompute_num_layers = block_size
        stack = HybridStack(
            config,
            HybridStackSubmodules(mamba_layer=_recording_mamba_spec()),
            layer_type_list=[Symbols.MAMBA],
            post_layer_norm=False,
            pg_collection=_process_groups(),
        ).cuda()

        events = []
        # HybridStack reads the runtime CP fields, so the boundary metadata must be real.
        boundary_packed_seq_params = PackedSeqParams()
        layer_packed_seq_params = object()

        class _RecordingCPLayoutState:
            input_hidden_states = None
            finalized_hidden_states = None

            def prepare_layer(self, layer_index, hidden_states):
                assert layer_index == 0
                assert hidden_states.shape[-1] == 3 * config.hidden_size
                events.append("cp_prepare")
                return hidden_states, layer_packed_seq_params

            def get_layer_padding_mask(self, layer_index, default, masks):
                assert layer_index == 0
                assert masks is None
                return default

            def finalize_layer(self, layer_index, hidden_states):
                assert layer_index == 0
                events.append("cp_finalize")
                self.input_hidden_states = hidden_states
                self.finalized_hidden_states = hidden_states + 1.0
                return self.finalized_hidden_states

            def get_layer_padding_mask(self, layer_index, default, padding_masks_by_layout):
                return default

        cp_layout_state = _RecordingCPLayoutState()

        class _RecordingCPLayoutManager:
            def build_forward_state(
                self, packed_seq_params, packed_seq_params_by_layout=None, thd_plan=None
            ):
                assert packed_seq_params is boundary_packed_seq_params
                assert packed_seq_params_by_layout is None
                assert thd_plan is None
                events.append("cp_build")
                return cp_layout_state

        stack._cp_layout_manager = _RecordingCPLayoutManager()
        stack.layers[0].event_log = events

        replay_inputs = []
        original_finalize = ResidualStreamRecomputeContext.finalize

        def record_replay_finalize(context, hidden_states):
            events.append("replay_finalize")
            replay_inputs.append(hidden_states)
            return original_finalize(context, hidden_states)

        monkeypatch.setattr(ResidualStreamRecomputeContext, "finalize", record_replay_finalize)

        hidden_states = torch.randn(4, 3, config.hidden_size, device="cuda", requires_grad=True)
        output = stack(
            hidden_states=hidden_states,
            attention_mask=None,
            packed_seq_params=boundary_packed_seq_params,
        )

        assert stack.layers[0].received_packed_seq_params is layer_packed_seq_params
        assert stack.layers[0].received_residual_recompute_context is not None
        assert len(replay_inputs) == 1
        if block_size == 1:
            assert events == [
                "cp_build",
                "cp_prepare",
                "mamba_forward",
                "replay_finalize",
                "cp_finalize",
            ]
            assert replay_inputs[0] is cp_layout_state.input_hidden_states
        else:
            assert events == [
                "cp_build",
                "cp_prepare",
                "mamba_forward",
                "cp_finalize",
                "replay_finalize",
            ]
            assert replay_inputs[0] is cp_layout_state.finalized_hidden_states
        assert output.shape == hidden_states.shape

    @pytest.mark.parametrize("block_size", [1, 2])
    def test_hybrid_mtp_stack_stays_ordinary_width_and_skips_residual_replay(self, block_size):
        config = _wide_recompute_config(num_layers=1)
        config.residual_stream_recompute_num_layers = block_size
        stack = HybridStack(
            config,
            HybridStackSubmodules(attention_layer=_ordinary_recording_layer_spec()),
            layer_type_list=[Symbols.ATTENTION],
            post_layer_norm=False,
            is_mtp_layer=True,
            pg_collection=_process_groups(),
        ).cuda()
        hidden_states = torch.randn(4, 3, config.hidden_size, device="cuda", requires_grad=True)

        output = stack(hidden_states=hidden_states, attention_mask=None)
        output.square().mean().backward()

        assert output.shape == hidden_states.shape
        assert not stack.uses_wide_residual_stream
        assert stack.residual_stream_readout is None
        layer = stack.layers[0]
        assert type(layer) is _RecordingOrdinaryTransformerLayer
        assert layer.is_mtp_layer
        assert not layer.supports_wide_residual_connections
        for operation in ("read", "write"):
            assert layer._get_residual_connection_for_self_attention(operation=operation) is None
            assert layer._get_residual_connection_for_mlp(operation=operation) is None
        assert not layer.received_residual_recompute_kwarg
        assert hidden_states.grad is not None

    def test_full_iteration_cuda_graph_replay_with_shortcut_and_wide_residual(self):
        """Capture and replay shortcut MoE + wide residual + residual_stream recompute."""
        graphed_config = TransformerConfig(
            num_layers=4,
            hidden_size=8,
            num_attention_heads=2,
            normalization="RMSNorm",
            hidden_dropout=0.0,
            bias_dropout_fusion=False,
            use_cpu_initialization=True,
            num_moe_experts=2,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            moe_token_dispatcher_type="alltoall",
            moe_pad_expert_input_to_capacity=True,
            moe_expert_capacity_factor=1.0,
            moe_shortcut_connection=True,
            moe_shortcut_post_norm=True,
            wide_residual=WideResidualConfig(
                num_streams=3,
                streamwise_sigmoid_init_scale=0.01,
                learned_retention=True,
                retention_init=0.999,
                retention_max_forget=0.10,
            ),
            recompute_granularity="selective",
            recompute_modules=["residual_stream"],
            residual_stream_recompute_num_layers=4,
            cuda_graph_impl="full_iteration",
        )
        reference_config = copy.deepcopy(graphed_config)
        reference_config.cuda_graph_impl = "none"
        reference_config.recompute_granularity = None
        reference_config.recompute_modules = ["core_attn"]
        reference_config.residual_stream_recompute_num_layers = None

        submodules = HybridStackSubmodules(
            mamba_layer=_two_stage_mamba_spec(), moe_layer=_shortcut_moe_spec()
        )
        layer_types = [Symbols.MAMBA, Symbols.MOE, Symbols.MAMBA, Symbols.MOE]

        torch.manual_seed(1234)
        reference = HybridStack(
            reference_config,
            submodules,
            layer_type_list=layer_types,
            post_layer_norm=False,
            pg_collection=_process_groups(),
        ).cuda()
        graphed = HybridStack(
            graphed_config,
            submodules,
            layer_type_list=layer_types,
            post_layer_norm=False,
            pg_collection=_process_groups(),
        ).cuda()
        graphed.load_state_dict(reference.state_dict())

        assert len(graphed.layers) == 2
        assert all(isinstance(layer, ShortcutMoEBlock) for layer in graphed.layers)

        first_input = torch.randn(4, 2, graphed_config.hidden_size, device="cuda")
        second_input = torch.randn(4, 2, graphed_config.hidden_size, device="cuda")
        static_input = first_input.detach().clone().requires_grad_(True)

        def forward_backward_func(**_):
            graphed.zero_grad(set_to_none=False)
            if static_input.grad is not None:
                static_input.grad.zero_()
            output = graphed(hidden_states=static_input, attention_mask=None)
            loss = output.square().mean()
            loss.backward()
            return [{"loss": loss}]

        step_kwargs = dict(
            model=[torch.nn.Identity()],
            data_iterator=None,
            num_microbatches=1,
            seq_length=4,
            forward_only=False,
        )

        machine = RerunStateMachine(mode=RerunMode.DISABLED)
        with (
            patch("megatron.core.full_cuda_graph.get_all_rng_states", return_value={}),
            patch("megatron.core.full_cuda_graph.get_rerun_state_machine", return_value=machine),
        ):
            FullCudaGraphWrapper.reset_cuda_graph()
            StaticBufferLoader.static_buffers = {"training": [], "validation": []}
            full_cuda_graph._shared_graph_pool = None
            try:
                wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
                # Eager warmup, then capture on the first input.
                for _ in range(2):
                    first_result = wrapper(**step_kwargs)
                torch.cuda.synchronize()
                assert FullCudaGraphWrapper.cuda_graph["training"] is not None
                first_loss = first_result[0]["loss"].detach().clone()

                # Replay the captured graph on a second input.
                with torch.no_grad():
                    static_input.copy_(second_input)
                replayed_result = wrapper(**step_kwargs)
                torch.cuda.synchronize()
                replayed_loss = replayed_result[0]["loss"].detach().clone()
            finally:
                FullCudaGraphWrapper.reset_cuda_graph()
                StaticBufferLoader.static_buffers = {"training": [], "validation": []}
                full_cuda_graph._shared_graph_pool = None
                torch.cuda.synchronize()

        reference_input = second_input.detach().clone().requires_grad_(True)
        reference_loss = (
            reference(hidden_states=reference_input, attention_mask=None).square().mean()
        )
        reference_loss.backward()

        assert not torch.allclose(replayed_loss, first_loss)
        torch.testing.assert_close(replayed_loss, reference_loss)
        torch.testing.assert_close(static_input.grad, reference_input.grad)
        assert all(parameter.grad is not None for parameter in graphed.parameters())
        _assert_matching_gradients(reference, graphed)
