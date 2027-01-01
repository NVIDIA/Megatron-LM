# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Tests for streamwise wide-residual branch connections."""

from dataclasses import fields

import pytest
import torch
from torch import nn

from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.transformer.layer_interface import LayerAuxOutputs
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.streamwise_residual_ops import streamwise_sigmoid_writeback
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.wide_residual import (
    LearnedWideResidualRetention,
    StreamwiseSigmoidMap,
    StreamwiseSigmoidResidualReadout,
    StreamwiseSigmoidWideResidualConnection,
    StreamwiseSigmoidWideResidualRead,
    expand_wide_residual_stream,
    has_combined_residual_keys,
)
from megatron.core.transformer.wide_residual_config import WideResidualConfig
from megatron.core.transformer.wide_residual_transformer_layer import WideResidualTransformerLayer
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.single_rank


def _wide_config(
    *,
    num_streams: int = 3,
    init_scale: float = 0.0,
    learned_retention: bool = False,
    **config_overrides,
) -> TransformerConfig:
    values = dict(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        hidden_dropout=0.0,
        bias_dropout_fusion=False,
        use_cpu_initialization=True,
        wide_residual=WideResidualConfig(
            num_streams=num_streams,
            streamwise_sigmoid_init_scale=init_scale,
            learned_retention=learned_retention,
            retention_init=0.999,
            retention_max_forget=0.10,
        ),
    )
    values.update(config_overrides)
    return TransformerConfig(**values)


def _process_groups() -> ProcessGroupCollection:
    return ProcessGroupCollection()


class _ActiveBranch(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        del args, kwargs

    def forward(self, hidden_states, *args, **kwargs):
        del args, kwargs
        return hidden_states


class _AdditiveAttention(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        del args, kwargs
        self.last_hidden_size = None

    def forward_interface(self, hidden_states, aux_inputs):
        self.last_hidden_size = hidden_states.shape[-1]
        bias = torch.ones(
            hidden_states.shape[-1], device=hidden_states.device, dtype=hidden_states.dtype
        )
        return 2.0 * hidden_states, LayerAuxOutputs(bias=bias)


class _AdditiveMLP(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        del args, kwargs
        self.last_hidden_size = None

    def forward_interface(self, hidden_states, aux_inputs):
        self.last_hidden_size = hidden_states.shape[-1]
        return 3.0 * hidden_states, LayerAuxOutputs()


class _ParameterizedAttention(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        del args, kwargs
        self.scale = nn.Parameter(torch.randn(()))

    def forward_interface(self, hidden_states, aux_inputs):
        return self.scale * hidden_states, LayerAuxOutputs()


class _ParameterizedMLP(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        del args, kwargs
        self.scale = nn.Parameter(torch.randn(()))

    def forward_interface(self, hidden_states, aux_inputs):
        return self.scale * hidden_states, LayerAuxOutputs()


class _ResidualReturningNorm(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        del args, kwargs
        self.returns_residual = True

    def forward(self, hidden_states):
        return hidden_states, hidden_states


@pytest.mark.parametrize("num_streams", [True, 1, 0, -1])
def test_wide_residual_config_rejects_invalid_num_streams(num_streams):
    error = TypeError if isinstance(num_streams, bool) else ValueError
    with pytest.raises(error):
        WideResidualConfig(num_streams=num_streams)


@pytest.mark.parametrize(
    ("retention_init", "max_forget"), [(0.999, 0.0), (0.999, 1.0), (0.90, 0.10), (1.0, 0.10)]
)
def test_wide_residual_config_validates_bounded_retention(retention_init, max_forget):
    with pytest.raises(ValueError):
        WideResidualConfig(
            num_streams=3,
            learned_retention=True,
            retention_init=retention_init,
            retention_max_forget=max_forget,
        )


def test_wide_residual_config_rejects_negative_map_init_scale():
    with pytest.raises(ValueError, match="streamwise_sigmoid_init_scale"):
        WideResidualConfig(num_streams=3, streamwise_sigmoid_init_scale=-0.01)


@pytest.mark.parametrize(
    ("override", "expected_error"),
    [
        ({"enable_mhc_connections": True}, "mutually exclusive"),
        ({"inference_fuse_tp_communication": True}, "fuse_tp_communication"),
        ({"heterogeneous_block_specs": True}, "heterogeneous_block_specs"),
        ({"overlap_moe_expert_parallel_comm": True}, "overlap_moe_expert_parallel_comm"),
        (
            {"num_layers": 2, "pipeline_model_parallel_size": 2, "pipeline_dtype": torch.bfloat16},
            "pipeline_model_parallel_size",
        ),
    ],
)
def test_transformer_config_rejects_unsupported_wide_residual_modes(override, expected_error):
    with pytest.raises((ValueError, NotImplementedError), match=expected_error):
        _wide_config(**override)


def test_transformer_config_accepts_fp32_wide_residual_stream():
    config = _wide_config(
        bf16=True,
        fp32_residual_connection=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
    )

    assert config.fp32_residual_connection
    assert config.pipeline_dtype == torch.float32


def test_transformer_config_accepts_mtp_with_wide_residual_replay():
    config = _wide_config(
        mtp_num_layers=2,
        recompute_granularity="selective",
        recompute_modules=["residual_stream"],
        residual_stream_recompute_num_layers=1,
    )

    assert config.mtp_num_layers == 2
    assert config.residual_stream_recompute_num_layers == 1


def test_transformer_config_accepts_shortcut_moe_with_wide_residual_replay():
    config = _wide_config(
        num_layers=2,
        num_moe_experts=1,
        moe_token_dispatcher_type="alltoall",
        moe_shortcut_connection=True,
        recompute_granularity="selective",
        recompute_modules=["residual_stream"],
        residual_stream_recompute_num_layers=1,
    )

    assert config.moe_shortcut_connection
    assert config.residual_stream_recompute_num_layers == 1


class TestStreamwiseSigmoidWideResidualRead:
    def test_initial_read_preserves_replicated_base_stream(self):
        config = _wide_config()
        residual_read = StreamwiseSigmoidWideResidualRead(
            config=config, layer_number=2, branch_name="shortcut_routed"
        )
        base = torch.randn(2, 3, config.hidden_size)

        shortcut_hidden = residual_read(expand_wide_residual_stream(base, 3))

        assert shortcut_hidden.shape == base.shape
        assert torch.allclose(shortcut_hidden, base)

    def test_read_owns_independent_trainable_controller(self):
        config = _wide_config(init_scale=0.01)
        residual_read = StreamwiseSigmoidWideResidualRead(
            config=config, layer_number=2, branch_name="shortcut_routed"
        )
        hidden_states = torch.randn(4, 3 * config.hidden_size, requires_grad=True)

        residual_read(hidden_states).square().mean().backward()

        gradient = residual_read.read_map.logit.grad
        assert gradient is not None
        assert torch.count_nonzero(gradient[: residual_read.num_streams]) > 0
        assert torch.count_nonzero(gradient[residual_read.num_streams :]) == 0
        assert hidden_states.grad is not None

    def test_read_converts_fp32_residual_to_parameter_dtype(self):
        config = _wide_config(bf16=True, params_dtype=torch.bfloat16, fp32_residual_connection=True)
        residual_read = StreamwiseSigmoidWideResidualRead(
            config=config, layer_number=2, branch_name="shortcut_routed"
        )
        hidden_states = torch.randn(
            4, 3 * config.hidden_size, dtype=torch.float32, requires_grad=True
        )

        branch_input = residual_read(hidden_states)
        branch_input.float().square().mean().backward()

        assert branch_input.dtype == torch.bfloat16
        assert hidden_states.grad is not None
        assert hidden_states.grad.dtype == torch.float32
        assert residual_read.read_map.logit.grad is not None

    def test_rejects_wrong_residual_stream_width(self):
        config = _wide_config()
        residual_read = StreamwiseSigmoidWideResidualRead(
            config=config, layer_number=2, branch_name="shortcut_routed"
        )

        with pytest.raises(ValueError, match="expected residual-stream hidden size"):
            residual_read(torch.randn(2, config.hidden_size))


class TestStreamwiseSigmoidWideResidualConnection:

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_mixed_precision_preserves_controller_logits(self, dtype):
        config = _wide_config(
            learned_retention=True,
            params_dtype=dtype,
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
        )
        controllers = nn.ModuleList(
            [
                StreamwiseSigmoidWideResidualRead(config, 1, "shortcut_routed"),
                StreamwiseSigmoidWideResidualConnection(config, 1, "test", operation="read"),
                StreamwiseSigmoidWideResidualConnection(config, 1, "test", operation="write"),
                StreamwiseSigmoidResidualReadout(config),
            ]
        )
        # These values round to the same number in both BF16 and FP16.
        logits = torch.tensor([1.0, 1.0001, 1.0002], dtype=torch.float32)
        checkpoint = {}
        for name, param in controllers.named_parameters():
            checkpoint[name] = torch.zeros_like(param, dtype=torch.float32)
            checkpoint[name][:3].copy_(logits)

        wrapped = Float16Module(config, controllers)
        wrapped.load_state_dict(checkpoint)
        for param in wrapped.parameters():
            torch.testing.assert_close(param[:3], logits, rtol=0, atol=0)

    def test_maps_materialize_expected_initial_factors(self):
        config = _wide_config(num_streams=3, init_scale=0.2)
        read_map = StreamwiseSigmoidMap(config, map_kind="read")
        write_map = StreamwiseSigmoidMap(config, map_kind="write")

        assert read_map(return_logits=True) is read_map.logit
        assert write_map(return_logits=True) is write_map.logit
        assert torch.allclose(read_map(), torch.full((3,), 1.0 / 3.0))
        assert torch.allclose(write_map().mean(), torch.tensor(1.0))

    def test_controller_at_minimum_shard_size_is_not_padded_again(self):
        read_map = StreamwiseSigmoidMap(_wide_config(num_streams=128), map_kind="read")

        assert read_map.logit.numel() == 128

    def test_component_constructors_validate_wide_configuration(self):
        base_config = TransformerConfig(
            num_layers=1, hidden_size=8, num_attention_heads=2, use_cpu_initialization=True
        )

        with pytest.raises(ValueError, match="StreamwiseSigmoidMap requires"):
            StreamwiseSigmoidMap(base_config, map_kind="read")
        with pytest.raises(ValueError, match="LearnedWideResidualRetention requires"):
            LearnedWideResidualRetention(
                base_config, layer_number=1, branch_name="test", num_streams=3
            )
        with pytest.raises(ValueError, match="StreamwiseSigmoidWideResidualConnection requires"):
            StreamwiseSigmoidWideResidualConnection(
                config=base_config,
                layer_number=1,
                branch_name="test",
                pg_collection=_process_groups(),
                operation="read",
            )
        with pytest.raises(ValueError, match="StreamwiseSigmoidResidualReadout requires"):
            StreamwiseSigmoidResidualReadout(base_config)

    def test_components_validate_controller_and_activation_shapes(self):
        config = _wide_config()

        with pytest.raises(ValueError, match="Unsupported streamwise sigmoid map kind"):
            StreamwiseSigmoidMap(config, map_kind="unsupported")
        with pytest.raises(ValueError, match="one controller per full-width stream"):
            LearnedWideResidualRetention(config, layer_number=1, branch_name="test", num_streams=2)
        with pytest.raises(ValueError, match="expected hidden size"):
            StreamwiseSigmoidResidualReadout(config)(torch.randn(2, 8))
        with pytest.raises(ValueError, match="greater than one"):
            expand_wide_residual_stream(torch.randn(2, 8), 1)

    def test_fp32_state_promotion_aliases_an_already_fp32_stream(self):
        """The defensive FP32 promotion must not allocate for normal FP32 model ingress."""

        config = _wide_config(bf16=True, params_dtype=torch.bfloat16, fp32_residual_connection=True)
        connection = StreamwiseSigmoidWideResidualConnection(
            config=config,
            layer_number=1,
            branch_name="test",
            pg_collection=_process_groups(),
            operation="read",
        )
        residual_stream = torch.randn(
            2, connection.residual_stream_hidden_size, dtype=torch.float32
        )

        branch_input, state = connection(residual_stream, fp32_residual_connection=True)

        assert branch_input.dtype == torch.float32
        assert connection.residual_stream(state).dtype == torch.float32
        assert connection.residual_stream(state) is residual_stream
        assert connection.residual_stream(state).data_ptr() == residual_stream.data_ptr()

    def test_read_output_dtype_does_not_change_fp32_connection_state(self):
        config = _wide_config(fp32_residual_connection=True)
        connection = StreamwiseSigmoidWideResidualConnection(
            config=config,
            layer_number=1,
            branch_name="test",
            pg_collection=_process_groups(),
            operation="read",
        )
        residual_stream = torch.randn(
            2, connection.residual_stream_hidden_size, dtype=torch.float32
        )

        branch_input, state = connection(
            residual_stream, fp32_residual_connection=True, branch_input_dtype=torch.bfloat16
        )

        assert branch_input.dtype == torch.bfloat16
        assert connection.residual_stream(state) is residual_stream

    @pytest.mark.parametrize(
        ("has_bias", "dropout_probability", "training", "expected_update_dtype"),
        [
            (False, 0.0, True, torch.bfloat16),
            (False, 0.1, False, torch.bfloat16),
            (True, 0.0, True, torch.float32),
            (False, 0.1, True, torch.float32),
            (True, 0.1, True, torch.float32),
        ],
        ids=(
            "no_bias_no_dropout",
            "eval_dropout",
            "bias",
            "active_dropout",
            "bias_and_active_dropout",
        ),
    )
    def test_write_defers_update_cast_only_when_bias_and_dropout_are_inactive(
        self, monkeypatch, has_bias, dropout_probability, training, expected_update_dtype
    ):
        config = _wide_config(fp32_residual_connection=True)
        connection = StreamwiseSigmoidWideResidualConnection(
            config=config,
            layer_number=1,
            branch_name="test",
            pg_collection=_process_groups(),
            operation="write",
        )
        residual_stream = torch.randn(
            2, connection.residual_stream_hidden_size, dtype=torch.float32
        )
        branch_update = torch.randn(2, connection.branch_hidden_size, dtype=torch.bfloat16)
        bias = (
            torch.randn(connection.branch_hidden_size, dtype=torch.bfloat16) if has_bias else None
        )
        observed = {}

        def record_writeback(residual, update, *args, **kwargs):
            del args, kwargs
            observed["update_dtype"] = update.dtype
            observed["update"] = update
            return residual

        def preserve_dropout_input(update, *args, **kwargs):
            del args, kwargs
            observed["dropout_input"] = update.detach().clone()
            return update

        monkeypatch.setattr(
            "megatron.core.transformer.wide_residual.streamwise_sigmoid_writeback", record_writeback
        )
        monkeypatch.setattr(
            "megatron.core.transformer.wide_residual.F.dropout", preserve_dropout_input
        )
        connection(
            (branch_update, bias),
            state=(residual_stream,),
            dropout_probability=dropout_probability,
            training=training,
        )

        assert observed["update_dtype"] == expected_update_dtype
        if expected_update_dtype == torch.bfloat16:
            assert observed["update"] is branch_update
            assert observed["update"].data_ptr() == branch_update.data_ptr()
        else:
            expected_dropout_input = branch_update.float()
            if bias is not None:
                expected_dropout_input = expected_dropout_input + bias.float()
            assert torch.equal(observed["dropout_input"], expected_dropout_input)

    def test_bias_and_dropout_keep_explicit_fp32_preprocessing_semantics(self):
        """The guarded path retains the original FP32 bias/dropout graph and gradients."""

        torch.manual_seed(8765)
        config = _wide_config(fp32_residual_connection=True, init_scale=0.01)
        connection = StreamwiseSigmoidWideResidualConnection(
            config=config,
            layer_number=1,
            branch_name="test",
            pg_collection=_process_groups(),
            operation="write",
        )
        residual = torch.randn(
            4, connection.residual_stream_hidden_size, dtype=torch.float32, requires_grad=True
        )
        update = torch.randn(
            4, connection.branch_hidden_size, dtype=torch.bfloat16, requires_grad=True
        )
        bias = torch.randn(connection.branch_hidden_size, dtype=torch.bfloat16, requires_grad=True)
        reference_residual = residual.detach().clone().requires_grad_()
        reference_update = update.detach().clone().requires_grad_()
        reference_bias = bias.detach().clone().requires_grad_()
        reference_logits = connection.write_map.logit.detach().clone().requires_grad_()
        grad_output = torch.randn_like(residual)

        torch.manual_seed(4321)
        output = connection(
            (update, bias), state=(residual,), dropout_probability=0.25, training=True
        )
        torch.manual_seed(4321)
        reference_preprocessed = torch.nn.functional.dropout(
            reference_update.float() + reference_bias.float(), p=0.25, training=True
        )
        reference = streamwise_sigmoid_writeback(
            reference_residual, reference_preprocessed, reference_logits, connection.num_streams
        )
        gradients = torch.autograd.grad(
            output, (residual, update, bias, connection.write_map.logit), grad_output
        )
        reference_gradients = torch.autograd.grad(
            reference,
            (reference_residual, reference_update, reference_bias, reference_logits),
            grad_output,
        )

        assert torch.equal(output, reference)
        for gradient, reference_gradient in zip(gradients, reference_gradients):
            assert gradient.dtype == reference_gradient.dtype
            assert torch.equal(gradient, reference_gradient)

    def test_initial_read_write_and_readout_preserve_base_stream(self):
        config = _wide_config(init_scale=0.0)
        reader, writer = (
            StreamwiseSigmoidWideResidualConnection(
                config=config, layer_number=1, branch_name="test", operation=operation
            )
            for operation in ("read", "write")
        )
        readout = StreamwiseSigmoidResidualReadout(config)
        base = torch.randn(2, config.hidden_size)
        residual_stream = expand_wide_residual_stream(base, 3)

        branch_input, state = reader(residual_stream)
        branch_update = torch.randn_like(base)
        output = writer(branch_update, state=state, dropout_probability=0.0, training=False)

        assert torch.allclose(branch_input, base)
        assert torch.allclose(output, expand_wide_residual_stream(base + branch_update, 3))
        assert torch.allclose(readout(output), base + branch_update)

    @pytest.mark.parametrize("sequence_parallel", [False, True])
    def test_controllers_have_replicated_tp_gradient_metadata(self, sequence_parallel):
        config = _wide_config(learned_retention=True)
        config.sequence_parallel = sequence_parallel
        reader, writer = (
            StreamwiseSigmoidWideResidualConnection(
                config=config, layer_number=1, branch_name="test", operation=operation
            )
            for operation in ("read", "write")
        )

        parameters = (
            reader.read_map.logit,
            writer.write_map.logit,
            writer.retention.retention_logit,
        )
        for parameter in parameters:
            assert parameter.allreduce
            assert not parameter.tensor_model_parallel
            assert parameter.sequence_parallel == sequence_parallel
            assert parameter.average_gradients_across_tp_domain is not sequence_parallel
        assert writer.retention.retention_logit.is_wide_residual_retention_parameter

    def test_nested_module_hooks_run_before_controller_access(self):
        config = _wide_config(learned_retention=True)
        reader, writer = (
            StreamwiseSigmoidWideResidualConnection(
                config=config, layer_number=1, branch_name="test", operation=operation
            )
            for operation in ("read", "write")
        )
        operations = []
        reader.read_map.register_forward_pre_hook(lambda *_: operations.append("read"))
        writer.write_map.register_forward_pre_hook(lambda *_: operations.append("write"))
        writer.retention.register_forward_pre_hook(lambda *_: operations.append("retention"))

        residual_stream = torch.randn(2, 3 * config.hidden_size)
        branch_input, state = reader(residual_stream)
        writer(branch_input, state=state, dropout_probability=0.0, training=False)

        assert operations == ["read", "retention", "write"]

    def test_gradients_reach_active_controllers_but_not_padding(self):
        config = _wide_config(init_scale=0.01, learned_retention=True)
        reader, writer = (
            StreamwiseSigmoidWideResidualConnection(
                config=config, layer_number=1, branch_name="test", operation=operation
            )
            for operation in ("read", "write")
        )
        residual_stream = torch.randn(4, 3 * config.hidden_size, requires_grad=True)
        branch_input, state = reader(residual_stream)
        output = writer(branch_input.square(), state=state, dropout_probability=0.0, training=True)
        output.square().mean().backward()

        parameters = (
            reader.read_map.logit,
            writer.write_map.logit,
            writer.retention.retention_logit,
        )
        for parameter in parameters:
            assert parameter.grad is not None
            assert torch.count_nonzero(parameter.grad[: reader.num_streams]) > 0
            assert torch.count_nonzero(parameter.grad[reader.num_streams :]) == 0

    def test_checkpoint_round_trip_is_strict(self):
        config = _wide_config(learned_retention=True)
        for operation in ("read", "write"):
            source = StreamwiseSigmoidWideResidualConnection(config, 1, "test", operation=operation)
            destination = StreamwiseSigmoidWideResidualConnection(
                config, 1, "test", operation=operation
            )
            with torch.no_grad():
                for parameter in source.parameters():
                    parameter[0].add_(0.25)

            state = source.state_dict()
            destination.load_state_dict(state, strict=True)
            expected_keys = (
                {"read_map.logit"}
                if operation == "read"
                else {"write_map.logit", "retention.retention_logit"}
            )
            assert set(state) == expected_keys
            for name, value in state.items():
                assert torch.equal(destination.state_dict()[name], value)

    def test_retention_initializes_to_requested_factor(self):
        config = _wide_config(learned_retention=True)
        retention = LearnedWideResidualRetention(
            config, layer_number=1, branch_name="test", num_streams=3
        )

        assert torch.allclose(retention(), torch.full((3,), 0.999), atol=1.0e-7)


class TestWideResidualStaticConstruction:
    def test_transformer_layer_submodules_has_no_wide_residual_fields(self):
        field_names = {field.name for field in fields(TransformerLayerSubmodules)}

        assert field_names.isdisjoint(
            {
                "residual_connection_self_attn",
                "residual_connection_cross_attn",
                "residual_connection_mlp",
            }
        )

    @pytest.mark.parametrize(
        ("self_attention", "mlp", "expected_connections"),
        [
            (_ActiveBranch, IdentityOp, {"self_attention"}),
            (IdentityOp, _ActiveBranch, {"mlp"}),
            (_ActiveBranch, _ActiveBranch, {"self_attention", "mlp"}),
        ],
        ids=("attention_only", "mlp_only", "attention_and_mlp"),
    )
    def test_static_subclass_constructs_connections_for_active_branches(
        self, self_attention, mlp, expected_connections
    ):
        layer_spec = ModuleSpec(
            module=WideResidualTransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=self_attention,
                self_attn_bda=(
                    get_bias_dropout_add if self_attention is not IdentityOp else IdentityFuncOp
                ),
                mlp=mlp,
                mlp_bda=get_bias_dropout_add if mlp is not IdentityOp else IdentityFuncOp,
            ),
        )

        layer = build_module(
            layer_spec,
            config=_wide_config(),
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        )

        assert layer_spec.module is WideResidualTransformerLayer
        assert type(layer) is WideResidualTransformerLayer
        for operation in ("read", "write"):
            connections = {
                "self_attention": layer._get_residual_connection_for_self_attention(
                    operation=operation
                ),
                "mlp": layer._get_residual_connection_for_mlp(operation=operation),
            }
            for branch_name, connection in connections.items():
                if branch_name in expected_connections:
                    assert isinstance(connection, StreamwiseSigmoidWideResidualConnection)
                    assert connection.operation == operation
                else:
                    assert connection is None
        if len(expected_connections) == 2:
            assert layer.residual_read_self_attn is not layer.residual_read_mlp

    def test_cross_attention_is_rejected_explicitly(self):
        layer_spec = ModuleSpec(
            module=WideResidualTransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=_ActiveBranch, cross_attention=_ActiveBranch, mlp=_ActiveBranch
            ),
        )

        with pytest.raises(NotImplementedError, match="cross-attention"):
            build_module(
                layer_spec,
                config=_wide_config(),
                layer_number=1,
                add_layer_offset=False,
                pg_collection=_process_groups(),
            )

    def test_ordinary_spec_with_wide_config_fails_without_mutation(self):
        submodules = TransformerLayerSubmodules(
            self_attention=_ActiveBranch,
            self_attn_bda=get_bias_dropout_add,
            mlp=_ActiveBranch,
            mlp_bda=get_bias_dropout_add,
        )
        layer_spec = ModuleSpec(module=TransformerLayer, submodules=submodules)
        original_submodules = dict(vars(submodules))

        with pytest.raises(ValueError, match="WideResidualTransformerLayer"):
            build_module(
                layer_spec,
                config=_wide_config(),
                layer_number=1,
                add_layer_offset=False,
                pg_collection=_process_groups(),
            )

        assert layer_spec.module is TransformerLayer
        assert layer_spec.submodules is submodules
        assert vars(submodules) == original_submodules

    def test_static_subclass_requires_wide_residual_config(self):
        config = TransformerConfig(
            num_layers=1, hidden_size=8, num_attention_heads=2, use_cpu_initialization=True
        )
        layer_spec = ModuleSpec(
            module=WideResidualTransformerLayer,
            submodules=TransformerLayerSubmodules(self_attention=_ActiveBranch),
        )

        with pytest.raises(ValueError, match="requires wide_residual"):
            build_module(
                layer_spec,
                config=config,
                layer_number=1,
                add_layer_offset=False,
                pg_collection=_process_groups(),
            )

    def test_static_subclass_is_rejected_for_mtp_auxiliary_stacks(self):
        layer_spec = ModuleSpec(
            module=WideResidualTransformerLayer,
            submodules=TransformerLayerSubmodules(self_attention=_ActiveBranch),
        )

        with pytest.raises(ValueError, match="MTP auxiliary stacks"):
            build_module(
                layer_spec,
                config=_wide_config(),
                layer_number=1,
                is_mtp_layer=True,
                add_layer_offset=False,
                pg_collection=_process_groups(),
            )

    @pytest.mark.parametrize(
        "config_overrides",
        [
            {"cuda_graph_impl": "local"},
            {"cuda_graph_impl": "transformer_engine"},
            {"cuda_graph_impl": "full_iteration"},
            {"enable_cuda_graph": True},
            {"external_cuda_graph": True},
        ],
        ids=("local", "transformer_engine", "full_iteration", "legacy_local", "legacy_te"),
    )
    def test_wide_residual_rejects_cuda_graphs(self, config_overrides):
        with pytest.raises(NotImplementedError, match="supports CUDA graphs only"):
            _wide_config(**config_overrides)

    def test_wide_residual_accepts_local_block_cuda_graphs(self):
        config = _wide_config(cuda_graph_impl="local", inference_cuda_graph_scope="block")
        assert config.inference_cuda_graph_scope.name == "block"


class TestWideResidualLayerIntegration:
    @staticmethod
    def _layer_spec(*, module=WideResidualTransformerLayer) -> ModuleSpec:
        return ModuleSpec(
            module=module,
            submodules=TransformerLayerSubmodules(
                self_attention=_AdditiveAttention,
                self_attn_bda=get_bias_dropout_add,
                mlp=_AdditiveMLP,
                mlp_bda=get_bias_dropout_add,
            ),
        )

    def test_disabled_path_preserves_ordinary_transformer_behavior(self):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            hidden_dropout=0.0,
            bias_dropout_fusion=False,
            use_cpu_initialization=True,
        )
        layer = build_module(
            self._layer_spec(module=TransformerLayer),
            config=config,
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        )
        hidden_states = torch.randn(2, 3, config.hidden_size, requires_grad=True)

        output, context = layer(hidden_states, attention_mask=None)

        assert context is None
        assert type(layer) is TransformerLayer
        assert not hasattr(layer, "residual_connection_self_attn")
        assert not hasattr(layer, "residual_connection_mlp")
        # The layer reaches 12x + 4 in several float32 steps. Where that value is near zero
        # the default relative tolerance is tighter than the rounding error, so add atol.
        assert torch.allclose(output, 12.0 * hidden_states + 4.0, atol=1.0e-5)

    @pytest.mark.parametrize(
        ("norm_field", "expected_error"),
        [
            ("input_layernorm", "self-attention residual connection"),
            ("pre_mlp_layernorm", "MLP residual connection"),
        ],
    )
    def test_residual_returning_norm_is_rejected_at_construction(self, norm_field, expected_error):
        config = _wide_config()
        layer_spec = self._layer_spec()
        setattr(layer_spec.submodules, norm_field, _ResidualReturningNorm)

        with pytest.raises(ValueError, match=expected_error):
            build_module(
                layer_spec,
                config=config,
                layer_number=1,
                add_layer_offset=False,
                pg_collection=_process_groups(),
            )

    def test_connection_construction_preserves_base_parameter_rng_order(self):
        base_config = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            hidden_dropout=0.0,
            use_cpu_initialization=True,
        )
        wide_config = _wide_config()
        submodules = TransformerLayerSubmodules(
            self_attention=_ParameterizedAttention,
            self_attn_bda=get_bias_dropout_add,
            mlp=_ParameterizedMLP,
            mlp_bda=get_bias_dropout_add,
        )
        baseline_spec = ModuleSpec(module=TransformerLayer, submodules=submodules)
        wide_spec = ModuleSpec(
            module=WideResidualTransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=_ParameterizedAttention,
                self_attn_bda=get_bias_dropout_add,
                mlp=_ParameterizedMLP,
                mlp_bda=get_bias_dropout_add,
            ),
        )

        torch.manual_seed(1234)
        baseline = build_module(
            baseline_spec,
            config=base_config,
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        )
        torch.manual_seed(1234)
        wide = build_module(
            wide_spec,
            config=wide_config,
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        )

        assert torch.equal(wide.self_attention.scale, baseline.self_attention.scale)
        assert torch.equal(wide.mlp.scale, baseline.mlp.scale)

    def test_layer_carries_wide_stream_while_branches_remain_ordinary_width(self):
        config = _wide_config(init_scale=0.0)
        layer = build_module(
            self._layer_spec(),
            config=config,
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        )
        # A local generator: the global RNG state depends on the tests that ran before this one
        # in the process, and some inputs put an element of 12 * base + 4 near zero, where the
        # default allclose tolerance (atol=1e-8) is below the rounding error.
        generator = torch.Generator().manual_seed(0)
        base = torch.randn(2, 3, config.hidden_size, generator=generator).requires_grad_()
        residual_stream = expand_wide_residual_stream(base, 3)

        output, context = layer(residual_stream, attention_mask=None)

        expected = expand_wide_residual_stream(12.0 * base + 4.0, 3)
        assert context is None
        assert output.shape[-1] == 3 * config.hidden_size
        # See test_disabled_path_preserves_ordinary_transformer_behavior for the atol.
        assert torch.allclose(output, expected, atol=1.0e-5)
        assert layer.self_attention.last_hidden_size == config.hidden_size
        assert layer.mlp.last_hidden_size == config.hidden_size

        output.sum().backward()
        connection_parameters = {
            name: parameter
            for name, parameter in layer.named_parameters()
            if "residual_read" in name or "residual_write" in name
        }
        assert connection_parameters
        assert all(parameter.grad is not None for parameter in connection_parameters.values())

    def test_layer_checkpoint_surface_and_strict_round_trip(self):
        config = _wide_config(learned_retention=True)
        source = build_module(
            self._layer_spec(),
            config=config,
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        )
        destination = build_module(
            self._layer_spec(),
            config=config,
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        )
        with torch.no_grad():
            source.residual_read_self_attn.read_map.logit[0].add_(0.25)
            source.residual_write_mlp.write_map.logit[1].sub_(0.125)

        state = source.state_dict()
        expected_connection_keys = {
            f"residual_{operation}_{branch}.{parameter}"
            for branch in ("self_attn", "mlp")
            for operation, parameter in (
                ("read", "read_map.logit"),
                ("write", "write_map.logit"),
                ("write", "retention.retention_logit"),
            )
        }
        connection_keys = {
            key for key in state if key.startswith(("residual_read_", "residual_write_"))
        }
        assert connection_keys == expected_connection_keys
        legacy = {
            key.replace("residual_read_", "residual_connection_").replace(
                "residual_write_", "residual_connection_"
            ): value
            for key, value in state.items()
        }
        destination.load_state_dict(legacy, strict=True)
        for key in state:
            assert torch.equal(destination.state_dict()[key], state[key])

    def test_layer_forward_invokes_connection_module_hooks(self):
        config = _wide_config()
        layer = build_module(
            self._layer_spec(),
            config=config,
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        )
        operations = []

        for branch, suffix in (("self_attention", "self_attn"), ("mlp", "mlp")):
            for operation in ("read", "write"):
                getattr(layer, f"residual_{operation}_{suffix}").register_forward_pre_hook(
                    lambda module, args, branch=branch, operation=operation: operations.append(
                        (branch, operation)
                    )
                )
        base = torch.randn(2, 3, config.hidden_size)

        layer(expand_wide_residual_stream(base, 3), attention_mask=None)

        assert operations == [
            ("self_attention", "read"),
            ("self_attention", "write"),
            ("mlp", "read"),
            ("mlp", "write"),
        ]


def test_sharded_state_dict_addresses_combined_residual_keys():
    """torch_dist loads must address residual_connection_{branch} tensors when told to."""
    Utils.initialize_model_parallel(1, 1)
    try:
        layer = build_module(
            TestWideResidualLayerIntegration._layer_spec(),
            config=_wide_config(learned_retention=True),
            layer_number=1,
            add_layer_offset=False,
            pg_collection=_process_groups(),
        )
        sharded = layer.sharded_state_dict(
            "decoder.layers.0.", metadata={"combined_residual_keys": True}
        )
    finally:
        Utils.destroy_model_parallel()
    keys = {key: value.key for key, value in sharded.items()}
    assert keys["decoder.layers.0.residual_read_mlp.read_map.logit"] == (
        "decoder.layers.0.residual_connection_mlp.read_map.logit"
    )
    assert keys["decoder.layers.0.residual_write_self_attn.retention.retention_logit"] == (
        "decoder.layers.0.residual_connection_self_attn.retention.retention_logit"
    )
    assert has_combined_residual_keys(keys.values())
