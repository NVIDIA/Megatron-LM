# Copyright (c) 2024-2026, NVIDIA CORPORATION. All rights reserved.

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.models.hybrid.hybrid_block import HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.ops.norm.torch_norm import WrappedTorchNorm
from megatron.core.ops.ssm.mamba2.mixer import HAVE_MAMBA_SSM
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.ssm.wide_residual_mamba_layer import WideResidualMambaLayer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig, cuda_graphs
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from megatron.core.transformer.wide_residual_config import WideResidualConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import Utils


@pytest.mark.internal
class TestMambaLayer:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        transformer_config = TransformerConfig(
            hidden_size=256,  # The Mamba layer places several constraints on this
            # Need to specify num_attention_heads and num_layers or TransformerConfig
            # will generate errors.
            num_layers=1,
            num_attention_heads=1,
            layernorm_epsilon=1e-6,
            use_cpu_initialization=True,
        )
        assert isinstance(hybrid_stack_spec.submodules, HybridStackSubmodules)
        assert isinstance(hybrid_stack_spec.submodules.mamba_layer.submodules, MambaLayerSubmodules)
        # Use an explicit norm so the test can verify the configured epsilon.
        mamba_submodules = replace(
            hybrid_stack_spec.submodules.mamba_layer.submodules, norm=WrappedTorchNorm
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        self.layer = MambaLayer(transformer_config, mamba_submodules, pg_collection=pg_collection)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_activation_must_be_positional(self):
        with pytest.raises(TypeError, match="hidden_states"):
            self.layer(hidden_states=torch.empty(0), attention_mask=None)

    def test_configured_layernorm_epsilon(self):
        assert self.layer.norm.eps == self.layer.config.layernorm_epsilon

    @pytest.mark.parametrize("fp32_residual", [False, True], ids=["bf16", "fp32"])
    def test_ordinary_mixer_hooks_preserve_helper_contract(self, fp32_residual, monkeypatch):
        self.layer.config = replace(
            self.layer.config,
            bf16=True,
            params_dtype=torch.bfloat16,
            fp32_residual_connection=fp32_residual,
        )
        self.layer.hidden_dropout = 0.0
        hidden_states = torch.randn(2, 3, 256, dtype=torch.bfloat16)
        norm = Mock(side_effect=lambda value: value)
        monkeypatch.setattr(self.layer.norm, "forward", norm)

        def fail_connection_lookup():
            pytest.fail("Ordinary Mamba helpers must not consult a wide-residual connection")

        monkeypatch.setattr(self.layer, "_get_residual_connection", fail_connection_lookup)
        prepare_residual = Mock(wraps=self.layer._prepare_residual)
        prepare_input = Mock(wraps=self.layer._prepare_mixer_input)
        apply_bda = Mock(wraps=self.layer._apply_mixer_bda)
        monkeypatch.setattr(self.layer, "_prepare_residual", prepare_residual)
        monkeypatch.setattr(self.layer, "_prepare_mixer_input", prepare_input)
        monkeypatch.setattr(self.layer, "_apply_mixer_bda", apply_bda)
        context = object()
        prepared, replay = self.layer._prepare_mixer_state(
            hidden_states, residual_stream_recompute_context=context
        )
        branch_input, residual = prepared
        prepare_residual.assert_called_once_with(hidden_states)
        prepare_input.assert_called_once_with(hidden_states)
        assert branch_input is hidden_states
        assert replay is None
        assert residual.dtype == (torch.float32 if fp32_residual else torch.bfloat16)
        assert norm.call_args.args[0] is hidden_states
        torch.testing.assert_close(residual, hidden_states.to(residual.dtype), rtol=0, atol=0)

        mixer_output = (torch.zeros_like(branch_input), None)
        output = self.layer._apply_mixer_update(mixer_output, residual, recompute_context=context)
        apply_bda.assert_called_once_with(mixer_output, residual)
        assert output.dtype == residual.dtype
        torch.testing.assert_close(output, residual, rtol=0, atol=0)

    def test_post_core_preserves_ordinary_argument_binding(self, monkeypatch):
        ssm_output, residual, projected = (torch.randn(2, 3, 256) for _ in range(3))
        mixer_output = (projected, None)
        project = Mock(return_value=mixer_output)
        write = Mock(return_value=projected)
        monkeypatch.setattr(self.layer.mixer, "forward_post_core_attn", project)
        monkeypatch.setattr(self.layer, "_apply_mixer_bda", write)
        inference_context, padding_mask = object(), object()

        for args, kwargs in (
            ((), {}),
            ((inference_context, padding_mask), {}),
            ((), dict(inference_context=inference_context, padding_mask=padding_mask)),
        ):
            assert (
                self.layer.forward_post_core_attn(ssm_output, residual, *args, **kwargs)
                is projected
            )
            project.assert_called_with(ssm_output)
            write.assert_called_with(mixer_output, residual)

        with pytest.raises(TypeError, match="multiple values.*inference_context"):
            self.layer.forward_post_core_attn(
                ssm_output, residual, inference_context, inference_context=inference_context
            )

    @pytest.mark.parametrize("fp32_residual", [False, True], ids=["bf16", "fp32"])
    def test_wide_mamba_two_stage_forward_backward(self, fp32_residual, monkeypatch):
        config = replace(
            self.layer.config,
            wide_residual=WideResidualConfig(num_streams=3, learned_retention=True),
            hidden_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            fp32_residual_connection=fp32_residual,
        )
        layer = (
            WideResidualMambaLayer(
                config,
                self.layer.submodules_config,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                    required_pgs=['tp', 'cp']
                ),
            )
            .cuda()
            .bfloat16()
        )

        def fail_base_residual_policy(*args, **kwargs):
            pytest.fail("Wide Mamba must dispatch residual policy through its own overrides")

        monkeypatch.setattr(MambaLayer, "_prepare_mixer_input", fail_base_residual_policy)
        monkeypatch.setattr(MambaLayer, "_prepare_residual", fail_base_residual_policy)
        monkeypatch.setattr(MambaLayer, "_apply_mixer_bda", fail_base_residual_policy)
        monkeypatch.setattr(MambaLayer, "_prepare_mixer_state", fail_base_residual_policy)
        monkeypatch.setattr(MambaLayer, "_apply_mixer_update", fail_base_residual_policy)
        dtype = torch.float32 if fp32_residual else torch.bfloat16
        hidden_states = torch.randn(16, 2, 3 * config.hidden_size, device="cuda", dtype=dtype)
        atomic_input = hidden_states.detach().clone().requires_grad_(True)
        atomic_output = layer(atomic_input)
        atomic_output.float().square().mean().backward()
        atomic_grads = {
            name: param.grad.clone()
            for name, param in layer.named_parameters()
            if param.grad is not None
        }

        layer.zero_grad(set_to_none=True)
        split_input = hidden_states.detach().clone().requires_grad_(True)
        stage_state = layer.forward_pre_attn_and_core_attn(split_input)
        assert len(stage_state) == 3
        split_output = layer.forward_post_core_attn(*stage_state)
        split_output.float().square().mean().backward()
        split_grads = {
            name: param.grad for name, param in layer.named_parameters() if param.grad is not None
        }

        torch.testing.assert_close(split_output, atomic_output, rtol=0, atol=0)
        torch.testing.assert_close(split_input.grad, atomic_input.grad, rtol=0, atol=0)
        assert split_grads.keys() == atomic_grads.keys()
        for name, grad in split_grads.items():
            torch.testing.assert_close(grad, atomic_grads[name], rtol=0, atol=0, msg=name)

        with pytest.raises(TypeError, match="connection_state"):
            layer.forward_post_core_attn(*stage_state[:2])

        write = Mock(return_value=split_output)
        monkeypatch.setattr(layer, "_apply_mixer_update", write)
        recompute_context = object()
        assert (
            layer.forward_post_core_attn(
                *stage_state, residual_stream_recompute_context=recompute_context
            )
            is split_output
        )
        assert write.call_args.args[1] is stage_state[2]
        assert write.call_args.kwargs["recompute_context"] is recompute_context

    def test_gpu_forward(self):
        layer = self.layer
        layer.cuda()
        layer.eval()
        micro_batch_size = 2
        sequence_length = 32
        hidden_states = torch.ones((sequence_length, micro_batch_size, layer.config.hidden_size))
        hidden_states = hidden_states.cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        )
        attention_mask = attention_mask.cuda()
        output = layer(hidden_states, attention_mask=attention_mask)
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == layer.config.hidden_size
        assert output.dtype == torch.float32


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_MAMBA_SSM, reason="requires the real Mamba2 kernels")
@pytest.mark.skipif(not is_te_min_version("2.10.0"), reason="requires TE graph reset support")
def test_mamba_te_graph_replays_two_microbatches_with_eager_moe_config(monkeypatch):
    """Mamba graphs remain independent of the eager TE MoE receive capacity."""
    from transformer_engine.pytorch.graph import make_graphed_callables

    if Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("The TE MoE configuration requires an even world size of at least two")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    model_parallel_cuda_manual_seed(123, te_rng_tracker=True, force_reset_rng=True)
    graphs = ()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        # Construct and warm up on the training stream, so retained AccumulateGrad
        # nodes cannot introduce the default stream into capture.
        with torch.cuda.stream(stream):
            config = TransformerConfig(
                num_layers=1,
                hidden_size=256,
                num_attention_heads=4,
                params_dtype=torch.bfloat16,
                bf16=True,
                use_cpu_initialization=True,
                use_te_rng_tracker=True,
                gradient_accumulation_fusion=False,
                hidden_dropout=0.0,
                attention_dropout=0.0,
                mamba_state_dim=16,
                mamba_head_dim=32,
                mamba_num_groups=1,
                cuda_graph_impl="transformer_engine",
                cuda_graph_modules=["mamba"],
                num_moe_experts=4,
                expert_model_parallel_size=2,
                moe_ffn_hidden_size=256,
                moe_router_topk=2,
                moe_router_load_balancing_type="none",
                moe_router_dtype="fp32",
                moe_grouped_gemm=True,
                gated_linear_unit=True,
                activation_func=torch.nn.functional.silu,
                add_bias_linear=False,
                moe_megakernel_backend="te",
                moe_router_fusion=True,
                moe_single_grouped_weight=True,
                moe_expert_rank_capacity_factor=None,
            )
            pg = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
            submodules = hybrid_stack_spec.submodules.mamba_layer.submodules
            graphed = MambaLayer(config, submodules, pg_collection=pg).cuda()
            reference = MambaLayer(
                replace(config, cuda_graph_impl="none", cuda_graph_modules=[]),
                submodules,
                pg_collection=pg,
            ).cuda()
            for layer in (graphed, reference):
                convert_module_to_dtype_except_fp32_marked(layer, torch.bfloat16)
            reference.load_state_dict(graphed.state_dict(), strict=True)
            assert cuda_graphs._te_cuda_graph_layer_is_graphable(graphed, config)
            parameters = dict(graphed.named_parameters())

            def inputs():
                return [
                    torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16) for _ in range(2)
                ]

            def forward_backward(layer, values):
                layer.zero_grad(set_to_none=True)
                hidden = [value.detach().clone().requires_grad_() for value in values]
                outputs = []
                for microbatch, value in enumerate(hidden):
                    layer.te_cuda_graph_current_microbatch = microbatch
                    outputs.append(layer(value))
                saved_outputs = [value.detach().clone() for value in outputs]
                input_grads = []
                # Match the capture schedule: both forwards remain outstanding
                # until the first backward, then backward in microbatch order.
                for value, output in zip(hidden, outputs):
                    output.float().square().mean().backward()
                    input_grads.append(value.grad.detach().clone())
                grads = {
                    name: param.grad.detach().clone()
                    for name, param in layer.named_parameters()
                    if param.grad is not None
                }
                return saved_outputs, input_grads, grads

            warmup = inputs()
            forward_backward(graphed, warmup)
            sample_args = tuple((value.detach().clone().requires_grad_(),) for value in warmup)
            with monkeypatch.context() as capture_patch:
                capture_patch.setattr(cuda_graphs, "_IS_GRAPH_CAPTURING", True)
                with cuda_graphs._keep_class_calls((graphed,)):
                    graphs = make_graphed_callables(
                        (graphed,), sample_args, _order=[1, 1, -1, -1], num_warmup_iters=3
                    )
            graphed.te_cuda_graphs = list(graphs)
            assert len(graphs) == 2
            replayed = []
            replay = torch.cuda.CUDAGraph.replay

            def record_replay(graph):
                replayed.append(graph)
                return replay(graph)

            def fail_eager_mixer(*args, **kwargs):
                pytest.fail("Mamba mixer ran in Python instead of replaying its CUDA graph")

            monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", record_replay)
            monkeypatch.setattr(graphed.mixer, "forward", fail_eager_mixer)
            for _ in range(2):
                values = inputs()
                expected = forward_backward(reference, values)
                replayed.clear()
                actual = forward_backward(graphed, values)
                assert len(replayed) == 4 and len({id(graph) for graph in replayed}) == 4
                for actual_values, expected_values in zip(actual[:2], expected[:2]):
                    for actual_value, expected_value in zip(actual_values, expected_values):
                        torch.testing.assert_close(
                            actual_value, expected_value, rtol=2e-2, atol=2e-3
                        )
                assert actual[2].keys() == expected[2].keys() == parameters.keys()
                for name, expected_grad in expected[2].items():
                    torch.testing.assert_close(
                        actual[2][name], expected_grad, rtol=3e-2, atol=2e-3, msg=name
                    )
                assert all(
                    dict(graphed.named_parameters())[name] is p for name, p in parameters.items()
                )
                # Update both models in place; replay must read the new weights.
                with torch.no_grad():
                    for layer in (graphed, reference):
                        for param in layer.parameters():
                            param.add_(param.grad, alpha=-1e-2)
    finally:
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        for graph in graphs:
            graph.reset()
        Utils.destroy_model_parallel()
